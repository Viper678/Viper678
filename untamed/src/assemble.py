"""cut the graded PNGs to the EDL, letterbox to 1920x1080 and mux with the score"""
import sys,os,subprocess,numpy as np,cv2; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from edl import starts; from tone import tone
out=sys.argv[1]; crf=sys.argv[2] if len(sys.argv)>2 else '15'; ev,N=starts(); k=0; n=0
p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','24','-i','-','-i','music.wav','-map','0:v','-map','1:a','-c:v','libx264','-preset','slow','-crf',crf,'-maxrate','22M','-bufsize','40M','-pix_fmt','yuv420p','-vf','scale=out_color_matrix=bt709:out_range=tv','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-c:a','aac','-b:a','256k','-ar','48000','-movflags','+faststart','-metadata','title=UNTAMED',out],stdin=subprocess.PIPE)
for t0,name,kind,L,src in ev:
    if kind=='card': d=f'card{k}'; k+=1
    else: d=name
    for f in range(L):
        fr=np.zeros((1080,1920,3),'u1')
        if kind!='black':
            q=f'out/{d}/{f+src:04d}.png'; im=cv2.imread(q)
            if im is None: print('MISSING',q); im=np.zeros((804,1920,3),'u1')
            im=tone(im,name); g=1.
            if name=='dawn': g=min(1,(f+1)/40.)*min(1,(L-1-f)/10.)
            if name=='howl': g=min(1,(f+1)/14.)
            if g<1: im=(im*(g**1.3)).astype('u1')
            fr[138:942]=im
        p.stdin.write(fr.tobytes()); n+=1
p.stdin.close(); p.wait(); print('frames',n,'exit',p.returncode)
