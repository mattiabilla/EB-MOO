import numpy as np

from pymoo.algorithms.base.genetic import GeneticAlgorithm
from pymoo.core.survival import Survival
from pymoo.docs import parse_doc_string
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.selection.rnd import RandomSelection
from pymoo.termination.max_eval import MaximumFunctionCallTermination
from pymoo.termination.max_gen import MaximumGenerationTermination
from pymoo.util.display.multi import MultiObjectiveOutput
from pymoo.util.misc import has_feasible, vectorized_cdist
from pymoo.optimize import minimize
from pymoo.problems import get_problem
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from scipy.spatial import distance_matrix


def pairwise_distance(X, G):
    """
    Compute the pairwise distance matrix using a metric tensor G.

    Parameters:
    X : np.ndarray of shape (n, d)  -> Input matrix
    G : np.ndarray of shape (d, d)  -> Metric tensor

    Returns:
    D : np.ndarray of shape (n, n)  -> Pairwise distance matrix
    """
    # Compute pairwise differences
    XG = X @ G  # Precompute X @ G for efficiency
    D_squared = np.sum(XG * X, axis=1, keepdims=True) - 2 * (XG @ X.T) + np.sum(X @ G * X, axis=1)

    # Ensure numerical stability (remove negative values due to floating-point errors)
    D_squared = np.maximum(D_squared, 0)

    return np.sqrt(D_squared)




class DQMOO(GeneticAlgorithm):

    def __init__(self,
                 ref_dir,
                 beta=0.5,
                 gamma=0,
                 #adapt_freq=0.1,
                 adapt_gamma = True,
                 pop_size=100,
                 sampling=FloatRandomSampling(),
                 selection=RandomSelection(),
                 crossover=SBX(eta=30, prob=1.0),
                 mutation=PM(eta=20),
                 eliminate_duplicates=True,
                 n_offsprings=None,
                 output=MultiObjectiveOutput(),
                 **kwargs):
        """

        Parameters
        ----------

        ref_dir : {ref_dir}
        adapt_freq : float
            Defines the ratio of generation when the reference directions are updated.
        pop_size : int (default = None)
            By default the population size is set to None which means that it will be equal to the number of reference
            line. However, if desired this can be overwritten by providing a positive number.
        sampling : {sampling}
        selection : {selection}
        crossover : {crossover}
        mutation : {mutation}
        eliminate_duplicates : {eliminate_duplicates}
        n_offsprings : {n_offsprings}

        """

        # set reference directions and pop_size
        self.ref_dir = ref_dir
        #if self.ref_dir is not None:
        #    if pop_size is None:
        #        pop_size = len(self.ref_dirs)
        self.beta = beta**2
        self.gamma = gamma
        self.adapt_gamma = adapt_gamma
        # the fraction of n_max_gen when the the reference directions are adapted
        #self.adapt_freq = adapt_freq

        w_b = 1/self.ref_dir
        w_b = w_b/np.linalg.norm(w_b)
        self.ref_dir = self.ref_dir/np.linalg.norm(self.ref_dir)

        """
        u_utb = np.expand_dims(w_b, axis=1).dot(np.expand_dims(w_b, axis=0))
        u_ut = np.expand_dims(self.ref_dir, axis=1).dot(np.expand_dims(self.ref_dir, axis=0))
        self.G = self.beta*u_ut +  (1-self.beta)*(np.eye(len(w_b)) - u_utb)
        """
        e = np.eye(len(w_b))
        T = np.zeros((len(w_b), len(w_b)))
        #print(T.shape)
        T[:, 0] = w_b

        for k in range(1, len(w_b)):
            z_k = np.zeros((len(w_b)))
            for i in range(k):
                
                z_k += ((e[:,k]@T[:, i])/(T[:, i]@T[:, i])) * T[:, i]

            T[:, k] = e[:, k] - z_k

        #print(T)
        for k in range(0, len(w_b)):
            T[:, k] = T[:, k]/np.linalg.norm(T[:, k])
        #print(T)
        T = np.linalg.inv(T)
        A = np.eye(len(w_b))
        A[0,0] = 1/self.beta
        #print(A)
        self.G = T.T @ A @ T

        # you can override the survival if necessary
        survival = kwargs.pop("survival", None)
        if survival is None:
            survival = DQSurvival(ref_dir, w_b, beta=self.beta, gamma=self.gamma, adapt_gamma=self.adapt_gamma, G=self.G)

        super().__init__(pop_size=pop_size,
                         sampling=sampling,
                         selection=selection,
                         crossover=crossover,
                         mutation=mutation,
                         survival=survival,
                         eliminate_duplicates=eliminate_duplicates,
                         n_offsprings=n_offsprings,
                         output=output,
                         **kwargs)


    def _setup(self, problem, **kwargs):
        """
          SET THE TERMINATION CRITERION
        """
        # if maximum functions termination convert it to generations
        if isinstance(self.termination, MaximumFunctionCallTermination):
            n_gen = np.ceil((self.termination.n_max_evals - self.pop_size) / self.n_offsprings)
            self.termination = MaximumGenerationTermination(n_gen)

        # check whether the n_gen termination is used - otherwise this algorithm can be not run
        if not isinstance(self.termination, MaximumGenerationTermination):
            raise Exception("Please use the n_gen or n_eval as a termination criterion to run RVEA!")

    def _advance(self, **kwargs):
        super()._advance(**kwargs)

        # get the  current generation and maximum of generations
        n_gen, n_max_gen = self.n_gen, self.termination.n_max_gen

        # each i-th generation (define by fr and n_max_gen) the reference directions are updated
        #if self.adapt_freq is not None and n_gen % np.ceil(n_max_gen * self.adapt_freq) == 0:
        #    self.survival.adapt()

    def _set_optimum(self, **kwargs):
        if not has_feasible(self.pop):
            self.opt = self.pop[[np.argmin(self.pop.get("CV"))]]
        else:

            nds = self.pop[[e for e, p in enumerate(self.pop) if p.get("opt")]]
            if len(nds)>0:
              self.opt = nds
            else:
              self.opt = self.pop

# ---------------------------------------------------------------------------------------------------------
# Survival Selection
# ---------------------------------------------------------------------------------------------------------

class DQSurvival(Survival):

    def __init__(self, ref_dir, w_b, beta, gamma, adapt_gamma, G) -> None:
        super().__init__(filter_infeasible=True)

        n_dim = len(ref_dir)

        self.beta = beta
        self.gamma = gamma
        self.adapt_gamma = adapt_gamma
        #self.niches = None
        #self.V, self.gamma = None, None
        self.ideal, self.nadir = np.full(n_dim, np.inf), None

        self.ref_dir = ref_dir
        self.w_b = w_b
        self.G = G
        self.gamma_history =  []
        #self.extreme_ref_dirs = np.where(np.any(vectorized_cdist(self.ref_dirs, np.eye(n_dim)) == 0, axis=1))[0]

        #self.V = calc_V(self.ref_dirs)
        #self.gamma = calc_gamma(self.V)
        #self.opt = None

    """
    def adapt(self):
        if self.nadir is not None:
            self.V = calc_V(calc_V(self.ref_dirs) * (self.nadir - self.ideal))
            self.gamma = calc_gamma(self.V)
    """
    def _do(self, problem, pop, n_survive, algorithm=None, n_gen=None, n_max_gen=None, **kwargs):

        if n_gen is None:
            n_gen = algorithm.n_gen - 1
        if n_max_gen is None:
            n_max_gen = algorithm.termination.n_max_gen

        # get the objective space values
        F = pop.get("F")

        # store the ideal and nadir point estimation for adapt - (and ideal for transformation)
        self.ideal = np.minimum(F.min(axis=0), self.ideal)

        # translate the population to make the ideal point the origin
        #     F = F - self.ideal

        # the distance to the ideal point
        #dist_to_ideal = np.linalg.norm(F, axis=1)
        #dist_to_ideal[dist_to_ideal < 1e-64] = 1e-64

        """ ??? """
        # normalize by distance to ideal
        #F_prime = F / dist_to_ideal[:, None]
        t = F


        """dis_on_ref = t @ self.ref_dir

        self.ref_dir_inv = 1 / self.ref_dir

        t2 = np.expand_dims(((t @ self.ref_dir_inv)/(np.linalg.norm(self.ref_dir_inv)**2)), axis=1) @ np.expand_dims(self.ref_dir_inv, axis=0)

        t_diff = t - t2
        dis_to_ref = np.linalg.norm(t_diff, axis=1)

        dis_m = distance_matrix(t, t)
        dis_m = dis_m + np.eye(dis_m.shape[0])
        #print(dis_m[0, 0])
        dis_m = 1/dis_m
        dis_m = dis_m - np.eye(dis_m.shape[0])
        #print(dis_m[0, 0])
        dis_m = np.sum(dis_m, axis=0)

        dir = self.beta * dis_on_ref + (1-self.beta) * dis_to_ref + self.gamma * dis_m
        """
        #print(t.shape)
        #print(self.G.shape)
        rec_dis = pairwise_distance(t, self.G)
        rec_dis = rec_dis + np.eye(rec_dis.shape[0]) + np.finfo(np.float32).eps
        rec_dis = 1/rec_dis
        rec_dis = rec_dis - np.eye(rec_dis.shape[0])

        #t0 = np.mean(t@self.w_b)
        #t0 = np.mean(t@self.w_b)
        t0 = np.min(t@self.w_b)
        #print(np.mean(np.linalg.norm(t, axis=1)))        
        if self.adapt_gamma:
            gam = self.gamma*((t0**2)*np.sqrt(len(self.w_b)))/(t.shape[0]*self.beta)
        else:
            gam = self.gamma
        #gam = min(gam, self.gamma)
        #gam = self.gamma
        self.gamma_history.append(gam)
        dir_ = np.sqrt(np.diag(t @ self.G @ t.T)) + gam * np.sum(rec_dis, axis=0)
        #print((np.sqrt(np.diag(t @ self.G @ t.T)))[0])
        #print((self.gamma * np.sum(rec_dis))[0])
        #print(dir.shape)
        # all individuals which will be surviving
        survivors = dir_.argsort()[:n_survive]



        for p in pop:
            p.set("opt", False)



        ret = pop[survivors]
        fronts, rank = NonDominatedSorting().do(ret.get("F"), return_rank=True, n_stop_if_ranked=n_survive)
        non_dominated = fronts[0]
        for p in ret[non_dominated]:
            p.set("opt", True)


        self.nadir = ret.get("F").max(axis=0)

        return ret    