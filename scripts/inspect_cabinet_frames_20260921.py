from pathlib import Path
from PIL import Image,ImageDraw
import json
root=Path('/root/blockdata/SparseRoute-WAM-Paper/results/paper_cabinet_terminal_20260921_v3/frames')
records=json.loads((root/'frame_metadata.json').read_text())
steps=[0,12,20,24,28,30,32,34,36,37,38,40]
canvas=Image.new('RGB',(1600,1260),'white'); draw=ImageDraw.Draw(canvas)
for i,step in enumerate(steps):
    im=Image.open(root/f'view180_step{step:03d}.png').resize((400,400))
    x=i%4*400;y=i//4*420;canvas.paste(im,(x,y))
    record=next(r for r in records if r['step']==step)
    draw.text((x+8,y+401),f"step {step}, slide={record['left_joint']:.4f}m, success={record['success']}",fill='black')
canvas.save(root.parent/'contact180.jpg')
