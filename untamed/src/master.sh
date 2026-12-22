# final mix: music.py writes work/music.wav; keep it as music_raw.wav, then:
ffmpeg -y -i music_raw.wav -af "bass=g=-3.5:f=80:w=.6,treble=g=3:f=2600:w=.6,acompressor=threshold=.045:ratio=1.55:attack=20:release=350:makeup=2.0:knee=6,alimiter=limit=.88:attack=4:release=80:level=false" -ar 48000 -c:a pcm_s16le music.wav
