"""Reusable null-calibrated graph factors, with no target labels in the fit API.

    model = fit(free, method='raw')
    likelihood = model.potentials(observed)
    posterior = model.predict_proba(observed)

Input is a [batch, nodes, periods, 16] array of noisy displacements.
Training also accepts an ungrouped [recordings, periods, 16] free pool.
Logits and marginal probabilities follow numpy.triu_indices(nodes, 1).
The calibrated physical model assumes unit coupling, slow rate .06,
unbiased Bernoulli edges and the resonant carrier in the replay protocol.
"""
from dataclasses import dataclass
from graphchallenge_mixture import calibration, np
from graphchallenge_tensor import factors, evaluate, fastbp
from graphchallenge_response import calibrate
from graphchallenge_rawmix import tables
from graphchallenge_rawresponse import calibrate_raw
from scipy.special import expit

def _recordings(y,training=False):
    z=np.ascontiguousarray(y,dtype=float)
    if training and z.ndim in (3,4):z=z.reshape(-1,1,*z.shape[-2:])
    if z.ndim!=4 or z.shape[-1]!=16 or z.shape[2]<5 or z.shape[0]<1:
        raise ValueError('Expected nonempty data, >=5 periods and 16 displacement readings per period.')
    if not training and not 2<=z.shape[1]<=11:
        raise ValueError('Assignment enumeration expects 2 to 11 nodes.')
    if not np.isfinite(z).all():raise ValueError('Readings must all be finite.')
    return z

@dataclass
class Model:
    method: str
    calibration: dict
    gain: float = 1.
    temperature: float = 1.
    diagnostics: dict | None = None

    def factors(self,y):
        """Return compact per-component quadratics, before gain and temperature."""
        y=_recordings(y)
        if self.method.startswith('frame'):
            return factors(y,self.calibration)
        return tables(y,self.calibration,average_force=self.method in ('force','both'),
                      average_noise=self.method in ('noise','both'))[:,:,None]

    def potentials(self,y):
        """Evaluate all 2**(nodes-1) assignment logits at each node."""
        return self.temperature*evaluate(self.factors(y),self.gain)

    def logits(self,y,batch=64):
        y=_recordings(y)
        if not isinstance(batch,int) or batch<1:raise ValueError('Use a positive integer batch size.')
        return np.concatenate([fastbp(self.potentials(y[j:j+batch]),y.shape[1])
                               for j in range(0,len(y),batch)])

    def predict_proba(self,y,batch=64):
        return expit(self.logits(y,batch=batch))

def fit(free,method='raw',*,seed=1885800000):
    """Supply free trajectories only. Response methods need an even total node count.
    'raw', 'frame', 'force', 'noise' and 'both' are deterministic.
    'frame_pair', 'raw_response' and 'raw_gain' draw conditional clocks.
    """
    y=_recordings(free,training=True)
    if method in ('raw','frame','force','noise','both'):
        return Model(method,calibration(y))
    if method=='frame_pair':
        cal,d=calibrate(y,seed)
        return Model(method,cal,float(d['pair_gain']),float(d['pair_temperature']),d)
    if method in ('raw_response','raw_gain'):
        cal,d=calibrate_raw(y,seed)
        return Model(method,cal,float(d['gain']),float(d['beta'])if method=='raw_response'else 1.,d)
    raise ValueError('Unknown calibration method')
