S=${WS:?set WS to a work folder that holds src/ work/ dl/}; cd $S/work; . $S/venv/bin/activate
r(){ for k in 1 2 3; do python $S/src/shots.py $1 $2 $3 $4 $5 $6 fr 2>&1 | grep -E "FRAME|Error|rror:|built"; done; touch fr/$1.done; }
r eagle 0 72 1 24 1
r howl 0 108 2 16 1
r elk 0 104 2 14 .9
r bearhead 0 60 2 14 .9
r bear 6 72 2 14 .9
r wolfeye 4 54 2 14 .9
r wolf 3 71 1 12 .8
r bison 3 87 1 12 .8
r horses 5 73 1 12 .8
r elkhead 4 54 2 12 .9
r elkhead 5 40 2 12 .9
r deer 0 50 1 12 .8
echo ALLDONE
