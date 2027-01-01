The Lindh metric includes the torsions unless `dihedrals` turns them off, also after `rgmin_precon_init`. An L-BFGS relaxation of 16 water molecules, of dodecane or of eicosane needs 22 % fewer force calls with them (geometric mean over 512 starts each).

An angle or a torsion counts in that metric when the product of its weights is at least 3e-3. Every pair of bonds had an angle, however weak they were. Most of the weak terms of a metal are gone with it, and its relaxation needs the same number of force calls.
