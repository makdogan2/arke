# One neuron with one input. Step 1: what it computes (the forward pass).

x = 2.0   # the input
y = 5.0   # the right answer for this input

w = 1.0   # weight: the neuron's first knob
b = 1.0   # bias: the neuron's second knob

pred = w * x + b     # the neuron's guess
error = pred - y     # how far the guess is from the right answer
loss = error ** 2    # the error squared: one number, never negative

print("pred ", pred)
print("error", error)
print("loss ", loss)
