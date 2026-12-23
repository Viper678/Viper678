S=${WS:?set WS to a work folder that holds src/ work/ dl/}; cd $S/work; . $S/venv/bin/activate
r(){ for k in 1 2 3; do python $S/src/shots.py $1 $2 $3 $4 $5 $6 fr 2>&1 | grep -E "FRAME|Error|rror:|built"; done; touch fr/$1.done; }
r eagle 4 70 1 48 1
r howl 0 108 2 16 1
ATH=.02 r bearhead 0 60 2 16 .9
ATH=.02 r bear 6 72 2 16 .9
ATH=.015 r deer 1 49 1 24 .9
ATH=.015 r elk 4 102 2 22 .9
ATH=.015 r horses 6 72 1 22 .9
ATH=.015 r bison 4 86 1 24 .9
ATH=.02 r wolf 4 70 1 14 .9
r elkhead 4 40 1 16 .9
r elkhead 40 54 2 16 .9
ATH=.02 r wolfeye 4 54 2 18 .9
echo ALLDONE
