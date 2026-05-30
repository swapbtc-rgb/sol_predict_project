from sklearn.datasets import make_regression
import matplotlib.pyplot as plt

x, y = make_regression(n_samples=50, n_features=1, n_informative=1, noise=10, random_state=11)
#50 объектов, 1 признак у каждого, 1 полезный, шум чтобы было интереснее обучаться,

fig = plt.figure(figsize=(10, 6))
plt.scatter(x, y)

plt.xlabel('feature')
plt.ylabel('target')
plt.show()
