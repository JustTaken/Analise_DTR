import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

#content = pd.read_csv("data/plan_plate/09_06_26_01.csv", index_col=False)

paths = ["data/plan_plate/09_06_26_01.csv", "data/plan_down/14_06_26_01.csv", "data/plan_up/20_06_26_01.csv", "data/plan_plate/10_06_26_02.csv", "data/plan_down/14_06_26_02.csv", "data/plan_up/20_06_26_02.csv", "data/plan_plate/10_06_26_03.csv", "data/plan_down/14_06_26_03.csv", "data/plan_up/20_06_26_03.csv", "data/plan_plate/10_06_26_04.csv", "data/plan_down/14_06_26_04.csv", "data/plan_up/20_06_26_04.csv"]


def show(path):
	content = pd.read_csv(path, index_col=False)
	current = content["AM1"].values
	# print(content["AM1"].values)

	# x = range(0, len(current))
	# current = x ** 2

	window_size = 10
	std = 3
	span = 880

	def diff(window):
		first = []
		second = []
		gt = []

		#for i in range(0, len(window) - 1):
		for i in range(window_size, len(window) - (window_size + 1)):
			f = np.mean(window[i - window_size:i])
			s = np.mean(window[i:i + window_size])

			if s - f > 0:
				gt.append(i)

			first.append(f)
			second.append(s)

		id = np.argmax(np.array(second) - np.array(first)) + window_size
		print(len(gt), gt[0] + window_size)

		return id

	def mean(window):
		m = window.copy()

		for i in range(window_size, len(window) - (window_size + 1)):
			m[i] = np.mean(window[i:i + window_size]) - np.mean(window[i - window_size:i])

		for i in range(0, window_size):
			m[i] = m[window_size]

		return m

	count = int(round(len(current) / span))

	for i in range(0, count):
		start = i * span
		end = (i + 1) * span
		y = current[start:end]
		x = range(0, len(y))

		y_mean = mean(y)
		x_mean = range(0, len(y_mean))
		# k = diff(y)

		mean_y = np.mean(y_mean)
		j = np.argmax(y_mean)
		center = np.interp(0.3, [0, 1], [mean_y, y_mean[j]])
		#std_mean = np.std(y_mean) * std
		first = np.argmax(y_mean > center)

		fig = plt.figure()

		ax = fig.add_subplot(2, 1, 1)
		ax.plot(x, y)
		ax.plot(x[first], y[first], 'ro')

		ax_2 = fig.add_subplot(2, 1, 2)
		ax_2.plot(x_mean, y_mean)

		ax_2.plot([0, len(y_mean)], [mean_y, mean_y])
		ax_2.plot([0, len(y_mean)], [center, center])

		# ax.plot(x[k - window_size:k + window_size], y[k - window_size:k + window_size], color='g', linewidth=3)

		# ax.plot(x[k], y[k], 'ro')

		plt.title("test")
		plt.show()
		plt.close(fig)

for path in paths:
	show(path)
