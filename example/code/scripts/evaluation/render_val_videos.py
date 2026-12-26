"""Save error-mask streaming renders and held-out-time comparisons for a scene split."""
from pathlib import Path
from bisect import bisect_right
from contextlib import ExitStack
import argparse,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from ff4dgs.inference.runtime import load_configuration,build_model,create_dataset,close_dataset,seed_all,write_json
from ff4dgs.inference.stream import ConsistencyMemory,MergedScene,uses_fixed_anchor_pose
from ff4dgs.inference.run import SequenceWriter
from ff4dgs.data.transforms.crop import apply_crop_shim_to_views
from ff4dgs.training.logger.metrics_logger import compute_lpips,compute_lpips_alex,compute_psnr,compute_ssim


def context_chunks(num_frames,size=4,stride=2):
 """Complete stride-grid chunks only, with exactly one shared boundary frame."""
 if size<2 or stride<1 or num_frames<2:raise ValueError('Need size>=2, stride>=1 and at least two source frames')
 inputs=list(range(0,num_frames,stride))
 if len(inputs)<size:raise ValueError('Not enough input frames for a complete chunk')
 return [inputs[i:i+size] for i in range(0,len(inputs)-size+1,size-1)]


def main(argv=None, *, dataset_factory=create_dataset, crop_views=apply_crop_shim_to_views, snapshot_frame=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--run-dir',type=Path);p.add_argument('--config-file',type=Path);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--split-file',type=Path,default=Path('splits/exo4d/sequences_val.txt'));p.add_argument('--frames',type=int,default=300)
 p.add_argument('--height',type=int,default=448);p.add_argument('--width',type=int,default=448);p.add_argument('--input-stride',type=int,default=2)
 p.add_argument('--frames-per-chunk',type=int,default=4,help='Input frames per complete chunk; one boundary input is shared')
 p.add_argument('--metrics-end',type=int,default=None,help='Inclusive source-frame offset for metrics; default: last input minus one')
 p.add_argument('--no-video',action='store_true',help='Save metrics and cameras only; no videos or comparison images')
 p.add_argument('--save-noveltime-png',action='store_true',help='Save each novel-time frame per camera as PNG: noveltime_png/<camera>/{render,gt}/FFFF.png (source frame number)')
 p.add_argument('--save-chunk-images',action='store_true',help='Also save every frame comparison grid under chunks/chunk_KK/ (a shared boundary frame belongs to the later chunk)')
 p.add_argument('--memory-fraction',type=float,default=.2);p.add_argument('--scene',action='append');p.add_argument('--eager',action='store_true');p.add_argument('--override',action='append',default=[])
 a=p.parse_args(argv);a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
 seed_all(111123);raw,cfg=load_configuration(a,test_stage=True)
 selection=bool(cfg.train.temporal_bank_gs_select)
 cfg.model.decoder.reuse_static_attributes=True
 from omegaconf import OmegaConf
 OmegaConf.update(raw,'model.decoder.reuse_static_attributes',True,force_add=True);OmegaConf.save(raw,a.output/'config.yaml')
 scenes=[s.strip() for s in a.split_file.read_text().splitlines() if s.strip()]
 if a.scene:scenes=[s for s in scenes if s in a.scene]
 if not scenes:raise ValueError('No requested split scenes')
 report=dict(split_file=str(a.split_file.resolve()),scenes=scenes,requested_source_frames_per_scene=a.frames,frames_per_chunk=a.frames_per_chunk,requested_metrics_end=a.metrics_end,protocol='Test-scene novel-time inference at observed cameras; not the official ExoRecon-6 benchmark. Encode stride-grid context frames only; RGB targets never enter encoder or mask. Complete shared-boundary chunks only; render through the last input; by default score through the preceding frame. Merge all retained GS for final rendering.',playback_fps=30,selection_enabled=selection,overrides=a.override,error_mask=dict(temporal_bank=selection,threshold=cfg.train.intra_gs_select_threshold,alpha_threshold=cfg.train.intra_gs_select_alpha_threshold,warmup=cfg.train.intra_gs_select_warmup),results=[],complete=False)
 report.update(media_saved=not a.no_video,metrics_source='uncompressed decoder RGB tensors',lpips_nets=['vgg','alex'])
 write_json(a.output/'run.json',report)
 dataset,_=dataset_factory(cfg,'val',111123)
 try:
  model,info=build_model(cfg,a.checkpoint);report['checkpoint']=info
  if not uses_fixed_anchor_pose(model):raise ValueError('This runner expects the specified fixed-anchor checkpoint')
  write_json(a.output/'run.json',report)
  device=next(model.parameters()).device;scale=cfg.dataset[0].exo4d_otf.view_sampler.require_timestamp_scale_frames()
  for name in scenes:
   seed_all(111123)  # Scene results do not depend on which worker or earlier scenes ran.
   folder=a.output/name;folder.mkdir();start=time.monotonic()
   frames_by_camera=dataset._anchor_sequence_frames(name);cameras=sorted(frames_by_camera)
   if len(cameras)!=4:raise ValueError(f'{name}: expected four cameras, got {cameras}')
   n=min(a.frames,min(len(frames_by_camera[c]) for c in cameras));plan=context_chunks(n,a.frames_per_chunk,a.input_stride)
   last_input=plan[-1][-1];metrics_end=last_input-1 if a.metrics_end is None else a.metrics_end
   if not 0<=metrics_end<=last_input:raise ValueError(f'{name}: metrics-end must be within 0..{last_input}')
   if snapshot_frame is not None and not plan[0][0] <= snapshot_frame <= last_input:
    raise ValueError(f'{name}: PLY frame {snapshot_frame} is outside the reconstructed sequence')
   origin=int(frames_by_camera[cameras[0]][0]['num_frame']);scene=MergedScene();memory=ConsistencyMemory();model.encoder.to(device)
   meta=dict(scene=name,camera_ids=cameras,source_frame_origin=origin,source_frames=n,frames_per_chunk=a.frames_per_chunk,chunk_frame_indices=plan,last_input_frame=last_input,render_frame_end=last_input,metrics_frame_start=0,metrics_frame_end=metrics_end,image_shape=[a.height,a.width],chunks=[],rendered_frames=0,complete=False)
   write_json(folder/'run.json',meta)
   def load(indices):
    source=dataset.get_frames_at_timesteps(name,torch.tensor(indices),cameras);data=dataset.load_frames(source,name)
    views=crop_views(dict(image=data['images'],extrinsics=data['extrinsics'],intrinsics=data['intrinsics']),(a.height,a.width))
    offset=torch.tensor([int(f['num_frame'])-origin for f in source],dtype=torch.float32)
    views.update(timestamp=offset/scale,temporal_frame=offset)
    return views
   with torch.no_grad():
    for index,indices in enumerate(plan):
     views=load(indices);batch=dict(context={k:v[None].to(device) for k,v in views.items()},num_cameras=[4],timestamp_scale_frames=[scale])
     encoded=memory.encode(model,batch);scene.append(encoded,batch,render_end=indices[-1])
     meta['chunks'].append(dict(chunk=index,source_indices=indices,selected=scene.counts[-1],selection_stats=encoded.intra_gs_selection_stats))
     write_json(folder/'run.json',meta)
     if index%5==0 or index==len(plan)-1:print(name,'encode',index+1,'/',len(plan),'GS',scene.counts[-1],flush=True)
     del encoded,batch,views
    torch.save(dict(cameras=scene.poses,intrinsics=scene.intrinsics,camera_ids=cameras),folder/'cameras.pt')
    updates=getattr(memory,'truncations',None)
    del memory;model.encoder.cpu();torch.cuda.empty_cache();scene.merge(device)
    meta['bank_lifespan_updates']=dict(events=len(updates or []),matched=scene.apply_end_times(updates) if updates else 0)
    del updates
    if snapshot_frame is not None:
     from ff4dgs.inference.ply_snapshot import export_snapshot

     chunk = bisect_right([frames[0] for frames in scene.frames], snapshot_frame) - 1
     timestamp = (torch.tensor(snapshot_frame, dtype=torch.float32) / scene.scale).to(device)
     snapshot = export_snapshot(
         folder, scene, model.decoder, snapshot_frame, timestamp, cameras[0],
         scene.poses[chunk, 0], scene.intrinsics[chunk, 0], load([snapshot_frame])['image'][0],
     )
     meta.update(complete=True, rendered_frames=1, media_saved=False, snapshot=snapshot,
                 total_selected_gaussians=sum(scene.counts), elapsed_seconds=time.monotonic()-start)
     write_json(folder/'run.json', meta)
     report['results'].append(dict(scene=name, output=str(folder.resolve()), snapshot=snapshot))
     del scene
     continue
    sh_diagnostic=None
    if scene.gaussians.opacity_sh is not None:
     coeff=scene.gaussians.opacity_sh;low,high=torch.aminmax(coeff)
     sh_diagnostic=dict(configured=bool(cfg.model.encoder.gaussian_adapter.use_opacity_sh),coefficients=coeff.numel(),nonzero_coefficients=int(torch.count_nonzero(coeff)),coefficient_abs_max=max(abs(float(low)),abs(float(high))),render_apply_calls=0)
     original_apply=model.decoder._apply_opacity_sh
     def counted_opacity_sh(*args,**kwargs):
      sh_diagnostic['render_apply_calls']+=1
      return original_apply(*args,**kwargs)
     model.decoder._apply_opacity_sh=counted_opacity_sh
     del coeff
    meta['total_selected_gaussians']=sum(scene.counts);meta['encoding_seconds']=time.monotonic()-start
    write_json(folder/'run.json',meta)
    rows=[];input_frames={f for chunk in plan for f in chunk};timeline=scene.render_frames('all',1).tolist()
    with ExitStack() as writers:
     if not a.no_video:
      import imageio.v2 as imageio
      from PIL import Image,ImageDraw
      compare=imageio.get_writer(folder/'comparison_gt_render_4views.mp4',fps=30,codec='libx264',quality=8,macro_block_size=1,ffmpeg_log_level='error',pixelformat='yuv420p');writers.callback(compare.close)
      rendered_writer=writers.enter_context(SequenceWriter(folder/'render',4,video=True,fps=30,png=False))
      novel_writer=writers.enter_context(SequenceWriter(folder/'noveltime_render',4,video=True,fps=15,png=False))
     for i,pred in enumerate(scene.render(model.decoder,mode='all',stride=1)):
      frame=timeline[i];gt=load([frame])['image'].float().clamp(0,1);rgb=pred[0].float().cpu().clamp(0,1)
      if not a.no_video:rendered_writer.append(pred)
      novel=frame not in input_frames
      if novel and not a.no_video:novel_writer.append(pred)
      if novel and a.save_noveltime_png:
       for c,camera in enumerate(cameras):
        for kind,img in (('render',rgb[c]),('gt',gt[c])):
         d=folder/'noveltime_png'/str(camera)/kind;d.mkdir(parents=True,exist_ok=True);Image.fromarray(img.permute(1,2,0).mul(255).round().byte().numpy()).save(d/f'{frame:04d}.png')
      if frame<=metrics_end:
       psnr=compute_psnr(gt,rgb)
       ssim=compute_ssim(gt,rgb);gt_device,rgb_device=gt.to(device),rgb.to(device)
       lp=compute_lpips(gt_device,rgb_device).cpu();lp_alex=compute_lpips_alex(gt_device,rgb_device).cpu()
       rows.append(dict(frame=frame,novel_time=novel,psnr_db=psnr.tolist(),ssim=ssim.tolist(),lpips=lp.tolist(),lpips_alex=lp_alex.tolist()))
      if not a.no_video:
       h,w=a.height,a.width;grid=Image.new('RGB',(w*4,(h+28)*2));draw=ImageDraw.Draw(grid)
       for c,camera in enumerate(cameras):
        x=(c%2)*w*2;y=(c//2)*(h+28)
        pair=torch.cat((gt[c],rgb[c]),dim=-1).permute(1,2,0).mul(255).round().byte().numpy();grid.paste(Image.fromarray(pair),(x,y+28));draw.text((x+8,y+7),f'{camera}  GT left | Render right  frame {frame}  '+('novel time' if novel else 'context time'),fill='white')
       compare.append_data(np.asarray(grid))
       if frame in (0,1,last_input//2,last_input):grid.save(folder/f'comparison_{frame:04d}.jpg',quality=92)
       if a.save_chunk_images:
        step=(a.frames_per_chunk-1)*a.input_stride;k=min(frame//step,max(0,(last_input-1)//step));cdir=folder/'chunks'/f'chunk_{k:02d}';cdir.mkdir(parents=True,exist_ok=True);grid.save(cdir/f'{frame:04d}.jpg',quality=92)
      if (i+1)%50==0 or i+1==len(timeline):
       meta['rendered_frames']=i+1;write_json(folder/'run.json',meta);print(name,'render',i+1,'/',len(timeline),flush=True)
    if sh_diagnostic is not None:model.decoder._apply_opacity_sh=original_apply
    meta['opacity_sh_diagnostics']=sh_diagnostic
    meta['media_saved']=not a.no_video
    def mean(selected,key='psnr_db'):return float(np.mean([v for row in selected for v in row[key]])) if selected else None
    novel_rows=[r for r in rows if r['novel_time']];context_rows=[r for r in rows if not r['novel_time']]
    meta.update(complete=True,rendered_frames=len(timeline),evaluated_frames=len(rows),mean_psnr_db=mean(rows),noveltime_psnr_db=mean(novel_rows),elapsed_seconds=time.monotonic()-start)
    summary={f'{split}_{key}':mean(sel,key) for split,sel in (('all',rows),('context',context_rows),('noveltime',novel_rows)) for key in ('psnr_db','ssim','lpips','lpips_alex')}
    summary.update(mean_psnr_db=meta['mean_psnr_db'],noveltime_psnr_db=meta['noveltime_psnr_db'],lpips_net='vgg',ssim='skimage win 11 gaussian',all_frames=len(rows),context_frames=len(context_rows),noveltime_frames=len(novel_rows),camera_count=len(cameras),rendered_frames=len(timeline),metrics_frame_start=0,metrics_frame_end=metrics_end)
    summary.update(lpips_alex_net='alex',metric_image_range=[0,1],metrics_source='uncompressed decoder RGB tensors')
    write_json(folder/'metrics.json',dict(summary=summary,camera_ids=cameras,frames=rows));write_json(folder/'run.json',meta)
    report['results'].append(dict(scene=name,output=str(folder.resolve()),frames=len(timeline),evaluated_frames=len(rows),total_selected_gaussians=meta['total_selected_gaussians'],summary=summary,mean_psnr_db=meta['mean_psnr_db'],noveltime_psnr_db=meta['noveltime_psnr_db']));write_json(a.output/'run.json',report)
    print('COMPLETE',report['results'][-1],flush=True);del scene;torch.cuda.empty_cache()
  report['complete']=True;write_json(a.output/'run.json',report)
 finally:close_dataset(dataset)

if __name__=='__main__':main()
