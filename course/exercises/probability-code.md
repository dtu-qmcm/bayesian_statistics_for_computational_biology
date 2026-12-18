# Exercise: probability with Danlak's batch records

## The data

Danlak, the company from the role play, has records of which bioreactor ran each batch and whether the batch failed. The module `src/course_exercises/probability.py` turns these records into a joint probability distribution, `JOINT`:

Reactor | Fail | Success
------- | ---- | -------
Agnes | 0.02 | 0.38
Hugo | 0.03 | 0.27
Old Reliable | 0.12 | 0.18

## Getting started

The module `src/course_exercises/probability.py` contains six unfinished functions, and `tests/test_probability.py` contains tests that check them. See [how to do the code exercises](code-exercises.md) for how to set up and run the tests. The [probability topic guide](../probability.md) links to explanations of the concepts that the functions use.

## Tasks

1. Fill in the functions in the order they appear in the module, running the tests after each one. Each function's docstring describes what it should return.
2. Agnes, Hugo and Old Reliable run 40%, 30% and 30% of Danlak's batches. What share of the failed batches does each reactor run? Would you blame Old Reliable for Danlak's failures?
