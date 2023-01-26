from z3 import *
import numpy as np

solver = Solver()
x1 = Bool('x1')
y1 = Bool('y1')
x2 = Bool('x2')
#  x1_i = Real('x1_i')
#  y1_i = Real('y1_i')

solver.add(Or(x1, y1))
solver.add(z3.Not(y1))
#  solver.add(Implies(x1, x1_i >= 20), x1_i >= 0)
#  solver.add(Implies(y1, y1_i >= 10), y1_i >= 0)

solved = solver.check()
print(solved)
print(solver.non_units())
print(solver.units())
#  print(solver.model())
#  data = np.array([x1, x2, y1, y2])
#
#  solver.add(Or(x1, Not(y1)))
#  solved = solver.check()
#  print(solver.model())
#
#  solver.add(Or(Not(x1), Not(y1)))
#  solved = solver.check()
#  print(solver.model())
#
#  solver.add(Or(Not(x1), Not(x2)))
#  solved = solver.check()
#  print(solver.model())
#
#  solver.add(Or(x1, Not(x2)))
#  solved = solver.check()
#  print(solver.model())
#
#  solver.add(Or(x1, Not(x2)))
#  solved = solver.check()
#  print(solver.model())
