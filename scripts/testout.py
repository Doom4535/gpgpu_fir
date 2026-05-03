from samples import *
import argparse

if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('inputA', help='The first file to compare')
	parser.add_argument('inputB', help='The second file to compare')
	args = parser.parse_args()

	vector = read_sample_file('.', args.inputA)
	test = read_sample_file('.', args.inputB)

	error = 0;

	assert(len(vector) == len(test))

	for i in range(len(vector)):
		error += abs(vector[i] - test[i])

	avg_error = error / len(vector)

	print("Total Error: {}".format(error))
	print("Avg Error: {}".format(avg_error))
