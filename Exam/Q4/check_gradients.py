"""Compare the Q4 derivatives with central differences of the stated loss."""
import numpy as np

def loss(x, d, b, w, t, a):
    gamma = np.linalg.norm((x - t) / a[:, None], axis=1)
    y = b + w @ ((gamma**2 - x.size) * np.exp(-gamma**2 / 2))
    return np.sum((y - d)**2) / 2

def gradients(x, d, b, w, t, a):
    q = np.sum((x - t)**2, axis=1) / a**2
    phi = (q - x.size) * np.exp(-q / 2)
    r = b + w @ phi - d
    factor = (w.T @ r) * (q - x.size - 2) * np.exp(-q / 2)
    return r, np.outer(r, phi), (factor / a**2)[:, None] * (x - t), factor * q / a

def check():
    rng = np.random.default_rng(5404)
    largest = np.zeros(4)
    count = 0
    for n, h, m in [(1, 1, 1), (3, 5, 2), (4, 2, 6)]:
        for case in range(10):
            x, d, b = rng.normal(size=n), rng.normal(size=m), rng.normal(size=m)
            w, t, a = rng.normal(size=(m, h)), rng.normal(size=(h, n)), rng.uniform(0.6, 2, size=h)
            if case == 0:
                t[0] = x  # gamma_1 = 0
            params = b, w, t, a
            for p, (param, exact) in enumerate(zip(params, gradients(x, d, *params))):
                for index in np.ndindex(param.shape):
                    v = param[index]
                    step = 5e-6 * max(1, abs(v))
                    param[index] = v + step
                    plus = loss(x, d, *params)
                    param[index] = v - step
                    minus = loss(x, d, *params)
                    param[index] = v
                    estimate = (plus - minus) / (2 * step)
                    largest[p] = max(largest[p], abs(estimate - exact[index]))
                    count += 1
                    np.testing.assert_allclose(estimate, exact[index], atol=2e-7, rtol=1e-7)
    print(f'{count} partial derivatives passed.')
    for name, err in zip(['bias', 'weight', 'center', 'scale'], largest):
        print(f'{name} maximum absolute error = {err:.3g}')

if __name__ == '__main__':
    check()
