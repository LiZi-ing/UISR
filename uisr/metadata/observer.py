"""Scoped, observational hooks into the unchanged native search.

No strings/tokens/tensors returned to the algorithm are replaced. Local-frame
observation is necessary because the native implementation discards bindings.
Ambiguous Counter/subtree ancestry remains UNKNOWN rather than inventing a
parameter registry from the final numeric expression.
"""
import ast
import functools
import inspect
import sys
import traceback

from .registry import MetadataRegistry, ast_occurrences


class ParameterTraceSession:
    def __init__(self, registry):
        if not isinstance(registry, MetadataRegistry):
            raise TypeError('MetadataRegistry required')
        self.registry = registry
        self.undo = []
        self.terminals = {}
        self.configs = {}
        self.config_objects = {}
        self.eval_scope = None
        self.draws = []
        self.last_cross = None
        self.last_sample_sources = []
        self.step_sources = []
        self.inputs = {}
        self.variants_seen = {}

    def safe(self, function, *args):
        try:
            return function(*args)
        except Exception:
            self.registry.errors.append({'operation': function.__name__,
                                         'traceback': traceback.format_exc()})
            return None

    def patch(self, owner, name, before=None, after=None):
        original = getattr(owner, name)

        @functools.wraps(original)
        def observed(*args, **kwargs):
            caller = sys._getframe(1)
            context = self.safe(before, args, kwargs, caller) if before else None
            try:
                result = original(*args, **kwargs)
            finally:
                del caller
            if after:
                self.safe(after, args, kwargs, result, context)
            return result
        self.undo.append((owner, name, original))
        setattr(owner, name, observed)

    def terminal(self, config, token, expression):
        key = id(expression)
        if key in self.terminals:
            return self.terminals[key]
        config_id = self.configs.setdefault(id(config), self.registry.identifier('GP_config'))
        self.config_objects[id(config)] = config
        source = self.registry.node('TERMINAL_CREATED', expression.str_func,
                                    source_terminal_id=config_id + ':token:' + str(token),
                                    token_id=int(token), terminal_type=expression.type_name)
        self.terminals[key] = source
        self.registry.associate(expression, source)
        if expression.type_name == 'FeedbackLiteral':
            pid = self.registry.parameter(
                self.registry.nodes[source]['source_terminal_id'], float(expression.literal_value), [],
                'FEEDBACK_FIXED_LITERAL', fixed_or_free_status='FIXED_RUNTIME_LITERAL',
                sharing_group=source, scientific_free_status='NOT_AUTHORIZED_AS_FREE')
            self.registry.nodes[source]['parameter_ids'] = [pid]
            if str(expression.literal_value) in ('E', 'pi'):
                self.registry.parameters[pid]['mathematical_constant'] = str(expression.literal_value)
        return source

    def config_after(self, args, kwargs, result, context):
        config = args[0]
        for token, exp in config.exp_dict.items():
            self.terminal(config, token, exp)

    def fitness_before(self, args, kwargs, caller):
        agent, indices = args
        previous = self.eval_scope
        terms = [self.terminal(agent.config_s, agent.index_to_expression[i].type,
                               agent.index_to_expression[i]) for i in indices]
        scope = self.registry.node('GP_PREFIX_EVALUATED',
                                   prefix_token_indices=list(indices), terminals=terms,
                                   parents=terms, generic_occurrences=[i for i, t in enumerate(terms)
                                   if self.registry.nodes[t]['terminal_type'] == 'C'])
        expressions = [agent.index_to_expression[i] for i in indices]
        position = 0

        def reconstruct():
            nonlocal position
            if position >= len(expressions):
                raise ValueError('Incomplete GP prefix')
            exp = expressions[position]
            position += 1
            return exp.str_func(*(reconstruct() for _ in range(exp.child))) if exp.child else exp.str_func
        try:
            raw = reconstruct()
            if position != len(expressions):
                raise ValueError('GP prefix has unused entries')
            self.registry.nodes[scope]['raw_source_AST'] = ast.dump(ast.parse(raw, mode='eval'), include_attributes=False)
            self.registry.nodes[scope]['raw_source_expression'] = raw
        except (ValueError, SyntaxError):
            self.registry.nodes[scope]['raw_source_AST'] = 'INVALID_NATIVE_PREFIX_NO_CERTIFICATE'
        self.eval_scope = scope
        return previous

    def fitness_after(self, args, kwargs, result, previous):
        self.eval_scope = previous

    def sample_after(self, args, kwargs, value, context):
        source = self.registry.node('PSE_CONSTANT_DRAW', value)
        pid = self.registry.parameter(source, str(value), ['$'], 'PSE_SAMPLED_CONSTANT',
                                      sharing_group=source)
        self.registry.nodes[source]['parameter_ids'] = [pid]
        self.draws.append(source)

    def cross_after(self, args, kwargs, result, context):
        self.last_cross = self.registry.node('CROSS_VARIABLE_GENERATED', repr(result),
                                             actual_expressions=list(result),
                                             parameter_ids=[], AST_mapping_status='COMPLETE_FIXED_RULE')

    def process_before(self, args, kwargs, caller):
        return list(args[1]), len(self.draws)

    def process_after(self, args, kwargs, result, context):
        expressions, start = context
        draws = iter(self.draws[start:])
        produced = {}
        generator = args[0]
        for raw in expressions:
            if not raw:
                continue
            prepared = raw
            for suffix in ('+', '**', '*'):
                if prepared.endswith(suffix):
                    prepared = prepared[:-len(suffix)]
                    break
            draw = next(draws)
            value = self.registry.nodes[draw]['expression']
            substituted = prepared.replace('C', value)
            for i, variable in enumerate(generator.variables):
                substituted = substituted.replace('X' + str(i + 1), variable)
            parents = self.registry.origins(raw)
            if 'C' in prepared:
                parents.append(draw)
            source = self.registry.node('PROCESS_GP_FORM', substituted, parents,
                                        raw_before_replacement=prepared,
                                        actual_draw=draw, draw_used='C' in prepared,
                                        source_mapping_status='DIRECT_TRANSFORMATION' if parents else 'UNKNOWN')
            produced.setdefault(substituted, []).append(source)
        # This is the observed native set-dedup relation, not parameter inference.
        for output in result:
            source = self.registry.node('NATIVE_SET_DEDUP_FORM', output, produced.get(output, []),
                                        source_mapping_status='ALTERNATIVE_ORIGINS_NOT_SHARED')
            self.registry.associate(output, source)

    def variants_before(self, args, kwargs, caller):
        local = caller.f_locals
        variants, symbols = local.get('symbols_sympy'), local.get('symbols')
        if variants is not None and id(variants) not in self.variants_seen:
            self.variants_seen[id(variants)] = variants
            size = len(symbols)
            labels = ('sympify', 'expand', 'together', 'powsimp', 'radsimp')
            for i, value in enumerate(variants):
                source = self.registry.node('NATIVE_SYMPY_VARIANT', value,
                                            self.registry.origins(symbols[i % size]),
                                            transform=labels[i // size],
                                            AST_mapping_status='UNKNOWN_REWRITE_DEPENDENCIES')
                self.registry.associate(value, source)
        return self.registry.origins(args[0])

    def subexpr_after(self, args, kwargs, result, parents):
        for value in result:
            source = self.registry.node('NATIVE_SUBEXPRESSION_POOL', value, parents or [],
                                        AST_mapping_status='UNKNOWN_SUBTREE_AFTER_REWRITE',
                                        reason='Native Counter pools equal subexpressions from several derivations; no source is sampled.')
            self.registry.associate(value, source)

    def sampler_before(self, args, kwargs, caller):
        return len(self.draws)

    def sampler_after(self, args, kwargs, result, context):
        # Exact appended-slot metadata was collected by the local line observer.
        recorded = self._sample_return_slots
        if len(recorded) != len(result):
            raise ValueError('Native sampled-slot metadata length mismatch')
        self.last_sample_sources = recorded

    def step_after(self, args, kwargs, result, context):
        best, tokens = result
        source = self.registry.node('GP_STEP_BEST', best, self.registry.origins(best),
                                    AST_mapping_status='UNKNOWN_IF_SOURCE_WAS_CANONICALIZED')
        self.registry.associate(best, source)
        self.step_sources = list(self.last_sample_sources)
        if len(self.step_sources) != len(tokens):
            raise ValueError('Returned step token metadata mismatch')

    def variable_before(self, args, kwargs, caller):
        return [self.registry.origins(value) for value in args[1]]

    def variable_after(self, args, kwargs, result, parents):
        for value, sources in zip(result, parents):
            node = self.registry.node('EXPLICIT_VARIABLE_RENAME', value, sources)
            self.registry.associate(value, node)

    def decode_after(self, args, kwargs, result, context):
        net, index = args[:2]
        key = id(net.current_expr_ls)
        if key not in self.inputs:
            offset = len(net.current_expr_ls) - len(self.step_sources)
            inputs = []
            for i, expression in enumerate(net.current_expr_ls):
                parents = [] if i < offset else [self.step_sources[i - offset]]
                source = self.registry.node('PSRN_INPUT_SLOT', expression, parents,
                                            slot=i, terminal_type='VARIABLE' if i < offset else 'GP_SELECTED_TOKEN')
                inputs.append(source)
            self.inputs[key] = (net.current_expr_ls, inputs)
        inputs = self.inputs[key][1]

        def tree(channel, layer_index):
            if len(net.list) + layer_index < 0:
                return inputs[channel], net.current_expr_ls[channel]
            layer = net.list[layer_index]
            if layer._get_name() == 'DRLayer':
                return tree(layer.get_op_and_offset(channel), layer_index - 1)
            operator, offsets = layer.get_op_and_offset(channel)
            children = [tree(int(i), layer_index - 1) for i in offsets[:1 if operator.is_unary else 2]]
            expression = operator.get_expr(*(value for _, value in children))
            source = self.registry.node('PSRN_OPERATOR_AST', expression, [item[0] for item in children],
                                        operator=operator.__class__.__name__, layer=layer_index,
                                        channel=int(channel), child_slots=[int(i) for i in offsets],
                                        AST=ast.dump(ast.parse(str(expression), mode='eval'), include_attributes=False))
            return source, expression
        root, expression = tree(int(index), -1)
        if expression != result:
            raise ValueError('Observed PSRN source tree disagrees with native Decode')
        source = self.registry.node('PSRN_DECODED', result, [root], global_channel_index=int(index),
                                    Decode_structure_verified=True)
        self.registry.associate(result, source)

    def pareto_before(self, args, kwargs, caller):
        return len(args[0].candidate_trace), [self.registry.origins(t[0]) for t in args[1]]

    def pareto_after(self, args, kwargs, result, context):
        count, parents = context
        for row in args[0].candidate_trace[count:]:
            if row['status'] != 'EVALUATED':
                continue
            roots = [identifier for group in parents for identifier in group]
            ancestry = self.registry.ancestry(roots)
            uncertain = [identifier for identifier in ancestry
                         if str(self.registry.nodes[identifier].get('AST_mapping_status', '')).startswith('UNKNOWN')]
            pids = sorted({p for identifier in ancestry
                           for p in self.registry.nodes[identifier].get('parameter_ids', [])})
            source = self.registry.node('THREE_OBJECTIVE_PARETO', row['expression'], roots,
                                        candidate_id=row['candidate_id'], retained=row['retained'])
            self.registry.associate(row['expression'], source)
            self.registry.candidates.append(dict(
                candidate_id=row['candidate_id'], expression=row['expression'],
                source_id=source, source_ancestry=ancestry, possible_parameter_dependencies=pids,
                parameter_registry_status='UNKNOWN' if uncertain or not roots else 'NO_UNRESOLVED_NODE_OBSERVED',
                unresolved_AST_nodes=uncertain, retained_at_evaluation=row['retained'],
                Train_SHA256=args[0].bound_posterior.binding['Train_SHA256'],
                GP_resource_identity=args[0].bound_posterior.resource_id,
                note='Dependencies are not certified occurrence bindings; no free-parameter count is inferred.'))

    def tokenized_after(self, args, kwargs, result, context):
        expression, config = args
        parents = self.registry.origins(expression)
        for token in result:
            terminal = config.exp_dict[token]
            source = self.terminal(config, token, terminal)
            if terminal.type_name == 'FeedbackLiteral':
                node = self.registry.node('FEEDBACK_LITERAL_USED', terminal.str_func, [source] + parents,
                                          scientific_free_status='NOT_A_GP_FREE_PARAMETER')
                self.registry.associate(terminal, node)

    def local_trace(self, frame, event, arg):
        self.safe(self.observe_frame, frame, event, arg)
        return self.local_trace

    def observe_frame(self, frame, event, arg):
        code, local = frame.f_code, frame.f_locals
        state = self.frame_states.setdefault(id(frame), {})
        if code is self.calc_code and event == 'return' and isinstance(arg, tuple) and len(arg) == 2:
            expression = arg[1]
            parents = [self.eval_scope] if self.eval_scope else []
            parents += state.get('input_parents', [])
            parents += self.registry.origins(local.get('symbols'))
            if 'x0' in local:
                template = str(local['symbols'])
                names = {n.id for n in ast.walk(ast.parse(template, mode='eval'))
                         if isinstance(n, ast.Name) and n.id.startswith('C') and n.id[1:].isdigit()}
                values = {name: local['x0'][int(name[1:]) - 1] for name in names}
                config = local['config_s']
                generic = next((self.terminal(config, k, v) for k, v in config.exp_dict.items()
                                if v.type_name == 'C'), 'UNKNOWN')
                if generic != 'UNKNOWN':
                    generic = self.registry.nodes[generic]['source_terminal_id']
                bound = self.registry.bind(self.registry.identifier('native_binding_scope'), template, values, generic)
                parents.append(bound)
            node = self.registry.node('NATIVE_GP_VALUE_SUBSTITUTION', expression, parents,
                                      raw_source_before_native_rewrite=state.get('input'),
                                      native_pre_substitution_AST=str(local.get('symbols')),
                                      AST_mapping_status='UNKNOWN_NATIVE_PRUNING_OR_CANONICALIZATION')
            self.registry.associate(expression, node)
        elif code is self.calc_code and event == 'line' and 'input' not in state:
            state['input'] = str(local['symbols'])
            state['input_parents'] = self.registry.origins(local['symbols'])
        elif code is self.sample_code:
            if event == 'line':
                pending = state.pop('append', None)
                if pending is not None and len(local.get('sampled_tokens', [])) > pending[0]:
                    branch = pending[1]
                    parents = ([self.draws[-1]] if branch == 'constant' else
                               [self.last_cross] if branch == 'cross' else
                               self.registry.origins(local['chosen_token']))
                    node = self.registry.node('PSE_TOKEN_APPENDED', local['chosen_token'], parents,
                                              branch=branch, AST_mapping_status='UNKNOWN_POOL_ALTERNATIVES' if branch == 'pool' else 'DIRECT_SOURCE')
                    state.setdefault('slots', []).append(node)
                text = self.lines[frame.f_lineno].strip()
                if 'chosen_token = sp.S(generate_cross_variable' in text:
                    state['branch'] = 'cross'
                elif 'chosen_token = sp.S(self.sample_const' in text:
                    state['branch'] = 'constant'
                elif 'chosen_token = random.choices' in text:
                    state['branch'] = 'pool'
                elif 'sampled_tokens.append(chosen_token)' in text:
                    state['append'] = (len(local['sampled_tokens']), state.get('branch', 'UNKNOWN'))
            elif event == 'return':
                slots = state.get('slots', [])
                if len(slots) != len(arg):
                    # Preserve an unresolved result when fallback sampling is used.
                    slots = [self.registry.node('SAMPLER_FALLBACK_RESULT', value,
                                                self.registry.origins(value),
                                                AST_mapping_status='UNKNOWN_FALLBACK_SOURCE') for value in arg]
                self._sample_return_slots = slots
        elif code is self.candidate_code and event == 'line':
            text = self.candidate_lines[frame.f_lineno].strip()
            if text.startswith('expr_sim = self.my_simplify'):
                state['raw'] = local['expr_best']
                state['parents'] = self.registry.origins(local['expr_best'])
            elif text == 'e_ls.append(expr_best)':
                value = local['expr_best']
                node = self.registry.node('NATIVE_CANDIDATE_EVALUATION', value, state.get('parents', []),
                                          original_source_expression=str(state.get('raw')),
                                          AST_mapping_status='UNKNOWN_NATIVE_SIMPLIFICATION_NODE_MAP',
                                          AST=ast.dump(ast.parse(str(value), mode='eval'), include_attributes=False))
                self.registry.associate(value, node)
        if event == 'return':
            self.frame_states.pop(id(frame), None)

    def global_trace(self, frame, event, arg):
        if frame.f_code in self.target_codes:
            return self.local_trace
        return None

    def __enter__(self):
        from model.token_generator.GP.model.config import Config
        from model.token_generator.GP.model.ga.agent import Agent
        from model.token_generator.GP.model.expr_utils import calculator
        from model.token_generator import gp
        from model.token_generator.GP.model import pipeline
        from model.models import PSRN
        from pse_streaming.adapter import private
        from uisr.integration.dm2_pareto import DM2ParetoRegressor
        if sys.gettrace() is not None:
            raise RuntimeError('Existing debugger/trace function must not be overwritten')
        self.calc_code = calculator.replace_parameter_and_calculate.__code__
        self.sample_code = gp.GP_TokenGenerator._generate_token_sample.__code__
        self.candidate_code = private.PSRN_Regressor.from_expr_MSE_ls_get_ermc_ls.__code__
        source_lines = inspect.getsourcelines(gp.GP_TokenGenerator._generate_token_sample)
        self.lines = {source_lines[1] + i: line for i, line in enumerate(source_lines[0])}
        source_lines = inspect.getsourcelines(private.PSRN_Regressor.from_expr_MSE_ls_get_ermc_ls)
        self.candidate_lines = {source_lines[1] + i: line for i, line in enumerate(source_lines[0])}
        self.frame_states = {}
        self.target_codes = {self.calc_code, self.sample_code, self.candidate_code}
        self.patch(Config, 'set_input', after=self.config_after)
        self.patch(Agent, '_fitness', self.fitness_before, self.fitness_after)
        self.patch(gp.GP_TokenGenerator, 'sample_const', after=self.sample_after)
        self.patch(gp, 'generate_cross_variable', after=self.cross_after)
        self.patch(gp.GP_TokenGenerator, 'process_all_form_to_tokens', self.process_before, self.process_after)
        self.patch(gp, 'get_last_subexprs', self.variants_before, self.subexpr_after)
        self.patch(gp.GP_TokenGenerator, '_generate_token_sample', self.sampler_before, self.sampler_after)
        self.patch(gp.GP_TokenGenerator, 'step', after=self.step_after)
        self.patch(gp.GP_TokenGenerator, 'replace_varname', self.variable_before, self.variable_after)
        self.patch(PSRN, 'get_expr', after=self.decode_after)
        self.patch(DM2ParetoRegressor, 'pareto_update_and_check', self.pareto_before, self.pareto_after)
        self.patch(pipeline, 'expression_to_tokens', after=self.tokenized_after)
        sys.settrace(self.global_trace)
        return self

    def __exit__(self, *exc):
        sys.settrace(None)
        for owner, name, original in reversed(self.undo):
            setattr(owner, name, original)
        self.undo.clear()
