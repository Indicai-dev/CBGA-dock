load simulation_movie/simulation.pdb, simulation
hide everything
show cartoon
color slate, chain A
select ligands, resn FAD or CBG
show sticks, ligands
color orange, resn CBG
color yellow, resn FAD
bg_color white
set ray_opaque_background, 1
set antialias, 2
orient simulation
zoom ligands, 8
