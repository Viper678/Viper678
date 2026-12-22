S=${WS:?set WS to a work folder that holds src/ work/ dl/}; cd $S/work; . $S/venv/bin/activate
r(){ for k in 1 2 3; do python $S/src/shots.py $1 0 -1 $2 $3 $4 fr 2>&1 | grep -E "FRAME|Error|rror:|built"; done; }
r eagle 1 24 1
r howl 2 16 1
r elk 2 14 .9
r bearhead 2 14 .9
r bear 2 14 .9
r wolfeye 2 14 .9
r bison 1 12 .8
r wolf 1 12 .8
r horses 1 12 .8
r elkhead 2 12 .9
r deer 1 12 .8
echo ALLDONE
