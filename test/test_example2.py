import gurobipy as gp
from gurobipy import GRB
import numpy as np

solver = gp.Model() # Convex solver for solving the MILP convex problem
### original
o1 = solver.addVar(vtype=GRB.CONTINUOUS, name="o1", ub = 1)

i2 = solver.addVar(vtype=GRB.CONTINUOUS, name="i2", lb = -1* GRB.INFINITY)
o2 = solver.addVar(vtype=GRB.CONTINUOUS, name="o2", lb = -1* GRB.INFINITY)

i3 = solver.addVar(vtype=GRB.CONTINUOUS, name="i3", lb = -1* GRB.INFINITY)
o3 = solver.addVar(vtype=GRB.CONTINUOUS, name="o3", lb = -1* GRB.INFINITY)

o4 = solver.addVar(vtype=GRB.CONTINUOUS, name="o4", lb = -1* GRB.INFINITY)

s = []
s.append(solver.addVar(vtype=GRB.CONTINUOUS, name="s0"))
s.append(solver.addVar(vtype=GRB.CONTINUOUS, name="s1"))
solver.update()

solver.setObjective(o2 + o3)
#  solver.setObjective(s[0] + s[1])
solver.update()

c = []
c.append(solver.addConstr(i2 == o1 + 0.5))
c.append(solver.addConstr(o2 >= i2))
c.append(solver.addConstr(o2 >= 0))
c.append(solver.addConstr(i3 == o1 - 0.5))
c.append(solver.addConstr(o3 >= i3))
c.append(solver.addConstr(o3 >= 0))
c.append(solver.addConstr(o4 == o2 + o3))
c.append(solver.addConstr(o4 <= 0.5))

#  c.append(solver.addConstr(o2 <= s[0]))
#  c.append(solver.addConstr(o3 <= s[1]))

solver.update()
#  c_x_l = solver.addConstr(x - 1 == s1, name = "x_lb")
#  c_x = solver.addConstr(x == 2, name = "x")
solver.optimize()
solver.write("IIS.lp")
print("write")

for idx, con in enumerate(c):
    print("id: {}, dual: {}".format(idx, con.pi))

print()
for idx, con in enumerate(s):
    print("id: {}, dual: {}".format(idx, con.rc))
