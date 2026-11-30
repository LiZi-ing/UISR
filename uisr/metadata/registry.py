"""Append-only source registry. Ambiguity is data, never a guessed binding."""
import ast
import hashlib
import json


def ast_occurrences(expression, names):
    tree = ast.parse(str(expression), mode='eval')
    found = {name: [] for name in names}

    def walk(node, path):
        if isinstance(node, ast.Name) and node.id in found:
            found[node.id].append(path)
        for field, value in ast.iter_fields(node):
            if isinstance(value, ast.AST):
                walk(value, path + '.' + field)
            elif isinstance(value, list):
                for i, child in enumerate(value):
                    if isinstance(child, ast.AST):
                        walk(child, path + '.' + field + '[' + str(i) + ']')
    walk(tree, '$')
    return ast.dump(tree, include_attributes=False), found


class MetadataRegistry:
    def __init__(self, run_id):
        self.run_id = str(run_id)
        self.parameters = {}
        self.nodes = {}
        self.candidates = []
        self.errors = []
        self._objects = {}  # Strong references prohibit accidental id reuse.
        self._counter = 0

    def identifier(self, kind):
        self._counter += 1
        return self.run_id + ':' + kind + ':' + str(self._counter)

    def node(self, event, expression=None, parents=(), **details):
        identifier = self.identifier(event)
        self.nodes[identifier] = dict(source_id=identifier, event=event,
                                      expression=None if expression is None else str(expression),
                                      parents=list(dict.fromkeys(parents)), **details)
        return identifier

    def associate(self, obj, identifier):
        entry = self._objects.setdefault(id(obj), (obj, []))
        if entry[0] is not obj:
            raise RuntimeError('Source object identity collision')
        if identifier not in entry[1]:
            entry[1].append(identifier)

    def origins(self, obj):
        entry = self._objects.get(id(obj))
        return list(entry[1]) if entry and entry[0] is obj else []

    def parameter(self, source_terminal_id, initial_value, occurrence_nodes,
                  terminal_type, *, sharing_group=None, fixed_or_free_status='UNKNOWN',
                  parameter_id=None, **details):
        pid = parameter_id or self.identifier('parameter')
        row = dict(parameter_id=pid, source_terminal_id=source_terminal_id,
                   initial_value=initial_value, occurrence_nodes=list(occurrence_nodes),
                   sharing_group=sharing_group, terminal_type=terminal_type,
                   fixed_or_free_status=fixed_or_free_status, **details)
        if pid in self.parameters and self.parameters[pid] != row:
            raise ValueError('Conflicting source identity')
        self.parameters[pid] = row
        return pid

    def bind(self, scope, template, values, terminal_id, *, terminal_type='GP_GENERIC_C'):
        names = list(values)
        tree, occurrences = ast_occurrences(template, names)
        pids = []
        for name in names:
            if not occurrences[name]:
                continue
            pid = scope + ':binding:' + name
            self.parameter(terminal_id, float(values[name]), occurrences[name], terminal_type,
                           sharing_group=pid, parameter_id=pid,
                           native_binding_name=name,
                           binding_evidence='Observed actual native pre-substitution AST and value array',
                           free_for_BIC='UNKNOWN_NOT_DECIDED')
            pids.append(pid)
        return self.node('NATIVE_PARAMETER_BINDING', template, parameterized_AST=tree,
                         parameter_ids=pids, native_scope=scope, AST_mapping_status='COMPLETE_AT_BINDING')

    def ancestry(self, identifiers):
        seen = set()
        stack = list(identifiers)
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(self.nodes[current].get('parents', ()))
        return sorted(seen)

    def export(self):
        return dict(schema_version=1, run_id=self.run_id, parameters=self.parameters,
                    nodes=self.nodes, candidates=self.candidates, errors=self.errors,
                    policy='No free/fixed scientific role inferred from equal values or final expression')

    def serialize(self):
        return json.dumps(self.export(), sort_keys=True, ensure_ascii=False, allow_nan=False)

    def save(self, path):
        payload = self.serialize()
        path.write_text(payload, encoding='utf-8')
        return hashlib.sha256(payload.encode()).hexdigest()

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding='utf-8'))
        if data['schema_version'] != 1:
            raise ValueError('Unsupported provenance schema')
        result = cls(data['run_id'])
        for key in ('parameters', 'nodes', 'candidates', 'errors'):
            setattr(result, key, data[key])
        # Restored snapshots are read-only records for this run, not a new source session.
        result._counter = max((int(key.rsplit(':', 1)[-1]) for key in result.nodes), default=0)
        return result
