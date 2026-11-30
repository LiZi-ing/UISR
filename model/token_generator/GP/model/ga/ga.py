import operator
import random
from typing import List

from deap import gp, algorithms
from deap import tools
from deap import creator
from deap import base

from ..config import Config
from ..expr_utils.exp_tree_node import Expression
from .agent import Agent as Game_GA
# import utils as utils
from .utils import multi_mutate, deap_to_tokens, tokens_to_deap

run = False


class MaterialReal:
    """DEAP grammar type marker only; no numerical wrapper."""


class MaterialNumericLeaf(MaterialReal):
    """A native generic C or fixed feedback literal, never an expression."""


def material_native_expression(pset, min_, max_, type_=None, full=False):
    """Native DEAP generation, conditioned on the material leaf type.

    DEAP's fixed-depth constructor cannot expand the leaf-only type. Direct
    leaf requests terminate immediately; failed typed native draws are retried
    with a finite bound, never repaired into different operators. Material-only
    conditioning/RNG differences are explicit; 4.1 never uses this function.
    """
    if type_ is MaterialNumericLeaf:
        return gp.genFull(pset, min_=0, max_=0, type_=type_)
    generator = gp.genFull if full else gp.genHalfAndHalf
    for _ in range(128):
        try:
            return generator(pset, min_=min_, max_=max_, type_=type_)
        except IndexError as error:
            if 'MaterialNumericLeaf' not in str(error):
                raise
    raise RuntimeError('Native typed material expression could not be generated in 128 draws')


class GAPipeline:
    def __init__(self, config_s: Config):
        """
        Initializing the genetic algorithm
        """
        self.exp_dict = config_s.exp_dict
        toolbox = base.Toolbox()
        self.config_s = config_s
        self.agent = Game_GA(toolbox=toolbox, config_s=config_s)
        var_num = sum(exp.child == 0 and exp.type_name != 'FeedbackLiteral'
                      for exp in self.exp_dict.values())
        material_typed = getattr(config_s, 'power_exponent_policy', None) == 'NUMERIC_LEAF_ONLY_FIXED'
        if material_typed:
            terminals = [exp for exp in self.exp_dict.values()
                         if exp.child == 0 and exp.type_name != 'FeedbackLiteral']
            pset = gp.PrimitiveSetTyped('MAIN',
                [MaterialNumericLeaf if exp.type_name == 'C' else MaterialReal for exp in terminals],
                MaterialReal)
        else:
            pset = gp.PrimitiveSet("MAIN", var_num)
        var_count = 0
        """
        Initializing the tokens of genetic algorithm
        """
        for num, exp in self.exp_dict.items():
            if not isinstance(exp, Expression): continue
            if exp.type_name == 'FeedbackLiteral': continue
            if exp.child == 0:
                pset.renameArguments(**{f'ARG{var_count}': f"exp{num}"})
                var_count += 1
            else:
                if material_typed:
                    arguments = ([MaterialReal, MaterialNumericLeaf] if exp.type_name == 'Pow'
                                 else [MaterialReal] * exp.child)
                    pset.addPrimitive(exp.func, arguments, MaterialReal, name=f'exp{num}')
                else:
                    pset.addPrimitive(exp.func, exp.child, name=f"exp{num}")
        """
        Initializing the toolbox of genetic algorithm
        """
        global run
        if not run:
            run = True
            creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
            creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMin)
        toolbox.register("expr", material_native_expression if material_typed else gp.genHalfAndHalf,
                         pset=pset, min_=1, max_=2)
        toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        toolbox.register("compile", gp.compile, pset=pset)
        toolbox.register("evaluate", self.agent.fitness)
        toolbox.register("select", tools.selTournament, tournsize=config_s.gp.tournsize)
        toolbox.register("mate", gp.cxOnePoint)
        if material_typed:
            toolbox.register('expr_mut', material_native_expression, min_=0, max_=2, full=True)
        else:
            toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
        toolbox.register("mutate", multi_mutate, expr=toolbox.expr_mut, pset=pset)
        toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=config_s.gp.max_height))
        toolbox.decorate("mutate",
                         gp.staticLimit(key=operator.attrgetter("height"), max_value=config_s.gp.max_height))
        self.toolbox = toolbox
        self.pset = pset

    def _sync_feedback_literals(self):
        """Expose bound literals to evaluation/conversion, not random grammar.

        Token IDs are append-only, so existing individuals and cache keys retain
        their identities. Fitness, selection and genetic operators are unchanged.
        """
        changed = False
        for token, exp in self.exp_dict.items():
            if exp.type_name != 'FeedbackLiteral':
                continue
            name = f'exp{token}'
            if name not in self.pset.mapping:
                ret = (MaterialNumericLeaf if getattr(self.config_s, 'power_exponent_policy', None)
                       == 'NUMERIC_LEAF_ONLY_FIXED' else object)
                self.pset.mapping[name] = gp.Terminal(name, True, ret)
            if token not in self.agent.token_to_index:
                self.agent.token_to_index[token] = len(self.agent.index_to_expression)
                self.agent.index_to_expression.append(exp)
                changed = True
        if changed:
            self.agent._all_keys = set(self.exp_dict)
            self.agent.available_cache.cache_clear()
            self.agent._get_excluded_nodes.cache_clear()

    def ga_play(self, pop_init: List[List[int]]) -> List[List[int]]:
        """
        Genetic Algorithm Run Function
        :param pop_init: part of the initial population
        :return: Result of the genetic algorithm(list of token list)
        """
        self._sync_feedback_literals()
        hof = tools.HallOfFame(20)
        pops = pop_init
        pop = self.config_s.gp.pops
        if len(pops) >= pop // 2: pops = random.sample(pops, pop // 2)
        pops = [creator.Individual(tokens_to_deap(p, self.pset)) for p in pops]
        pops += self.toolbox.population(n=pop - len(pops))
        _ = algorithms.eaSimple(pops, self.toolbox, self.config_s.gp.cxpb, self.config_s.gp.mutpb,
                                self.config_s.gp.times, halloffame=hof, verbose=False)
        return [deap_to_tokens(tokens) for tokens in hof]
