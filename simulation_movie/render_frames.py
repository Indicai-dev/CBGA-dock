
import pymol
from pymol import cmd
pymol.finish_launching(['pymol', '-cq'])
cmd.load(r'simulation_movie/simulation.pdb', 'simulation')
cmd.hide('everything')
cmd.show('cartoon')
cmd.color('slate', 'chain A')
cmd.select('ligands', 'resn FAD or CBG')
cmd.show('sticks', 'ligands')
cmd.color('orange', 'resn CBG')
cmd.color('yellow', 'resn FAD')
cmd.bg_color('white')
cmd.set('ray_opaque_background', '1')
cmd.set('antialias', '2')
cmd.orient('simulation')
states = cmd.count_states('simulation')
for state in range(1, states + 1):
    cmd.set('frame', state)
    cmd.frame(state)
    cmd.zoom('ligands', 8)
    cmd.ray(900, 700)
    cmd.png(r'simulation_movie/frames/frame_%04d.png' % state, 900, 700)
cmd.quit()
