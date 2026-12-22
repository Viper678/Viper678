# (name, kind, length_frames, source_start)   24 fps, 90 bpm -> 16 frames per beat
EDL=[('black','black',32,0),('dawn','dawn',128,0),('BEFORE THE RAILS','card',48,0),('elk','shot',96,4),('eagle','shot',64,4),('BEFORE THE FENCES','card',48,0),('bear','shot',64,6),('bearhead','shot',48,4),('THERE WAS ONLY THE WILD','card',48,0),
('wolf','shot',64,4),('wolfeye','shot',48,4),('deer','shot',48,1),('horses','shot',64,6),('bison','shot',80,4),('elkhead','shot',48,4),('wolf','shot',16,54),('horses','shot',16,56),('bearhead','shot',16,40),('bison','shot',16,70),('black','black',32,0),('howl','shot',104,2),('title','title',112,0),('end','end',64,0)]
def starts():
    t=0;o=[]
    for e in EDL: o.append((t,)+e); t+=e[2]
    return o,t
