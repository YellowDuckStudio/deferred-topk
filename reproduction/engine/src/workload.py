import numpy as np

CAL = [
    "Once upon a time, beyond the hills,",
    "The distance from Paris to London is",
    "import numpy as np\n\ndef sigmoid(x):\n    ",
    "record_id,category,total\n1,red,10\n2,blue,20\n3,",
]

def sample(v, ii, uniform):
    p = np.exp(v.astype("float64") - float(v[0]))
    t = np.cumsum(p)
    return int(ii[min(len(ii) - 1, np.searchsorted(t, t[-1] * uniform, side="right"))])
