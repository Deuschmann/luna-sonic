"""Illustrate a disclosed validation case: old pool empty, refreshed pool viable."""
import json
import imageio.v2 as imageio
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from kinetix.render.renderer_pixels import make_render_pixels
from impulse_probe import Experiment,ROOT


def main():
    source=json.loads((ROOT/"probe_output/impulse_validation/results.json").read_text())
    seed,index,dvx=20261202,4,2.
    case=next(c for c in source["cases"] if (c["trajectory_seed"],c["state_index"],c["dvx"])==(seed,index,dvx))
    control=next(c for c in source["cases"] if (c["trajectory_seed"],c["state_index"],c["dvx"])==(seed,index,0.))
    exp=Experiment()
    _,obs,state,previous,key,old,_=next(exp.new_states(seed,[index]))
    changed=exp.impulse(state,dvx)
    fresh,_=exp.fresh_three(key,exp.env.get_obs(changed))
    old_idx=case["selections"]["old_full_dynamics"]["index"]
    fresh_idx=case["selections"]["fresh3_full_dynamics"]["index"]
    initial_actions=jnp.stack([jnp.asarray(old[old_idx]),jnp.asarray(old[old_idx]),fresh[fresh_idx]])
    states=jax.tree.map(lambda a,b:jnp.stack([a,b,b]),state,changed)
    carry=(states,jnp.zeros(3,bool),jnp.zeros(3),jnp.zeros(3,bool),jnp.zeros(3,bool),jnp.zeros(3))
    render=jax.jit(make_render_pixels(exp.params,exp.static.replace(screen_dim=(512,512))))
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
    titles=['No impulse / same old action','Impulse +2 / old candidates','Impulse +2 / 3-step restart']
    frames=[]
    rng=jax.random.key(seed+index*997)
    for t in range(64):
        if t<8:actions=initial_actions[:,t]
        else:
            if (t-8)%4==0:
                rng,k=jax.random.split(rng);next_actions=exp.continuation(carry[0],k)
            actions=next_actions[:,(t-8)%4]
        carry=exp.advance(carry,actions[:,None,:])
        canvas=Image.new('RGB',(1152,448),'white');draw=ImageDraw.Draw(canvas)
        for k,title in enumerate(titles):
            st=jax.tree.map(lambda x:x[k],carry[0])
            frame=np.asarray(render(st)).round().clip(0,255).astype('uint8').transpose(1,0,2)[::-1]
            canvas.paste(Image.fromarray(frame).resize((384,384),Image.Resampling.NEAREST),(384*k,64))
            status='SUCCESS' if bool(carry[3][k]) else ('TERMINATED / NO SUCCESS' if bool(carry[1][k]) else 'RUNNING')
            draw.text((384*k+8,7),title,fill='black',font=font)
            draw.text((384*k+8,31),f'Step {t+1}/64 | {status}',fill=(0,120,30) if bool(carry[3][k]) else (150,40,20),font=font)
        frames.append(np.asarray(canvas))
    expected=[control['pools']['old']['success'][0][old_idx],case['pools']['old']['success'][0][old_idx],case['pools']['fresh3']['success'][0][fresh_idx]]
    np.testing.assert_array_equal(np.asarray(carry[3],int),expected)
    frames += [frames[-1]]*10
    out=ROOT/'probe_output/impulse_media';out.mkdir(exist_ok=True)
    imageio.mimsave(out/'impulse_example.gif',frames,duration=100,loop=0)
    imageio.mimsave(out/'impulse_example.mp4',frames,fps=10)
    Image.fromarray(frames[31]).save(out/'impulse_example_preview.png')
    (out/'example.json').write_text(json.dumps({'trajectory_seed':seed,'state_index':index,'dvx':dvx,
        'selected_old_index':old_idx,'selected_fresh3_index':fresh_idx,'success':expected,
        'selection_note':'Illustrative validation case selected because all 16 old candidate continuations fail to succeed and all 16 fresh3 continuations succeed. Aggregate validation includes all cases.',
        'playback':'10 fps, slowed relative to simulation; this is not measured inference latency.'},indent=2))
    print('Video outcomes match stored validation:',expected,flush=True)


if __name__=='__main__':main()
