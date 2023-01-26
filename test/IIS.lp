\ LP format - for model browsing. Use MPS format to capture full model detail.
Minimize
  o2 + o3 + 0 s0 + 0 s1
Subject To
 R0: - o1 + i2 = 0.5
 R1: - i2 + o2 >= 0
 R2: o2 >= 0
 R3: - o1 + i3 = -0.5
 R4: - i3 + o3 >= 0
 R5: o3 >= 0
 R6: - o2 - o3 + o4 = 0
 R7: o4 <= 0.5
Bounds
 o1 <= 1
 i2 free
 o2 free
 i3 free
 o3 free
 o4 free
End
