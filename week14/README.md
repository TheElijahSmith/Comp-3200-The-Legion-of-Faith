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

### Part 7 - Kevin

In the LSTM cell, "setting no gate upon remembrance" means forcing the forget gate (f) to 1 at every step. When f=1, the cell-state update c_t = f * c_(t-1) + i * g becomes pure accumulation: c_t = c_(t-1) + i * g, keeping 100% of the past memory forever. 
As shown in Part 3, removing this gate causes the cell state to run away. With the forget gate active, the maximum cell norm stays bounded near 0.96 at step 50. With f=1, it climbs to 5.18 at step 50, 10 by step 200, and 34 by step 2000 without ceiling. Once c_t grows that large, the exposed hidden view h_t = o * tanh⁡(c_t) breaks down because tanh⁡(c_t) saturates at +1 or -1. The output gate can no longer read subtle changes in the memory, drowning new signals beneath old ones. 
Both texts share the warning: "Recall faster and faster, each moment feeding the next." The discipline of the forget gate costs the illusion of keeping every single detail forever—it forces the network to discard old information. Yet letting irrelevant past states fall away is the only way the cell state stays in a usable range, allowing important memories to travel across long sequences without saturating and breaking the mind.

