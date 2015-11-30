# network.py

## Using library
numpy

## network status
| Layer | Number of neurons |
| Input Layer | 2 Neuron |
| Hidden Layer | 3 Neuron |
| Output Layer | 2 Neuron |

| Activation function | sigmoid function |
| cost function | mean squared error |

### Activation function
```python
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))
def sigmoid_prime(x):
    return sigmoid(x) * (1.0 - sigmoid(x))

sigmoid_vec = numpy.vectorize(sigmoid)
sigmoid_prime_vec = numpy.vectorize(sigmoid_prime)
```
