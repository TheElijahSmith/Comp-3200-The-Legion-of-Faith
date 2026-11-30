# What to Remember

## Overview

We make an LSTM this week by upgrading last week's model and adding a new lstm class that uses the automatic
backpropping of our forge model. And we show why an LSTM is necessarily better than just a recurrent network
because it fixes the issues that comes from recursively multiplying your gradient many times.

## Part Breakdown

### Part 1 - Elijah

We extend the engine by adding 3 new operations, index_select, softmax, and cross_entropy which are base helper 
functions for implementing the actual LSTM functionality.


### Part 2 - Kevin

Here the linear function gets a small improvement of an optional bias flag, we create an embedding function to
create a learnable lookup table of vectors containing the meaning of words, and lastly a crossentropy loss class
that returns the cross entropy loss of a tensor.

### Part 3 - Colson

Here we showcase the vanishing and exploding gradients that arise from just using a plain reccurent network, and then show how the cure (LSTM with additive memory) fixes the problem.

### Part 4 - Robert

This is the heart of the LSTM, we add a constructor that builds the 9 linear layers necessary for the lstm network
processing and updates, and the relevant forward pass necessary, and lastly a helper function to init the lstmcell
class hidden weights.

### Part 5 - Brady

This is a full trained example of our lstm on the old tongue dataset. It shows our model steadily learning the
meaning of the words.

### Part 6 - Brady

Tests to prove that our functions work.

### Part 7 - Elijah

An explanation of what happens when you set the forget gate value to 1, and why just accumulating cell state value
does not work.

