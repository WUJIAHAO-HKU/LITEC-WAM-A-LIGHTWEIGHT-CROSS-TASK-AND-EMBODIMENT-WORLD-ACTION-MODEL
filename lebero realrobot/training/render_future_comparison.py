"""Render the saved numerical diagnostic without generating or enhancing images."""
import argparse
from pathlib import Path
import torch
from PIL import Image,ImageDraw,ImageFont


def font(size,bold=False):
    paths=[Path('C:/Windows/Fonts')/('arialbd.ttf' if bold else 'arial.ttf'),
           Path('/usr/share/fonts/truetype/dejavu')/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')]
    for path in paths:
        if path.exists():return ImageFont.truetype(str(path),size)
    raise FileNotFoundError('Arial or DejaVu Sans required')

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
raw=torch.load(a.source,map_location='cpu',weights_only=False)
image=Image.new('RGB',(940,745),'white');d=ImageDraw.Draw(image)
d.text((24,18),'LiteC-WAM | Future prediction: decoder improvement',font=font(25,True),fill='#18324c')
d.text((24,57),'Same policy, same predicted future latent. Future step +8 from a recorded grasp context.',font=font(16),fill='#526579')
for view,label in enumerate(('Global camera','Right wrist camera')):
    top=98+view*295
    d.text((24,top),label,font=font(21,True),fill='#18324c')
    for col,(key,title) in enumerate([('truth','Recorded real future'),('old_prediction','Prediction: old decoder'),('new_prediction','Prediction: refined decoder')]):
        x=24+col*306
        d.text((x,top+32),title,font=font(17),fill='#33495f')
        tile=Image.fromarray(raw[key][7,view].permute(1,2,0).numpy())
        image.paste(tile.resize((224,224),Image.Resampling.NEAREST),(x,top+59))
d.text((24,705),'128px native outputs enlarged without enhancement. Offline diagnostic, not task-success evidence.',font=font(16),fill='#526579')
image.save(a.output)
