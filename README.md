# Sparkle wave net
This is a simple implementation in python, of the deep neural network architecture of wave net, proposed by Aaron van den Oord, Sander Dieleman, Heiga Zen, Karen Simonyan, Oriol Vinyals, Alex Graves, Nal Kalchbrenner, Andrew Senior, Koray Kavukcuoglu
in 2016 [link to paper](https://arxiv.org/abs/1609.03499). \
In this implementation, instead of using sequences of sound waves in order to predict the next wave, as in the paper, we predict the next character in a sequence of characters, using the same architecture as in the paper. More specific. the task
that the program does, is that tries to generate unique people's names, having previously trained in more than 30.000 names, that are inside the data/names.txt file. It has character encoding of length 10 and gets a sequence of 8 characters to predict the next,
but groups the characters in groups of two and feeds them simultaneously, in deeper layers of the network. Therefore, the first two characters are fed in the first layer, the next two in the second etc. (see the paper for details and have in mind that
this use case is for sequence of characters, not sound waves). \
An example of the network in action is inside the example.py file.

