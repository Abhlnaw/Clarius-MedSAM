function [mask,zRelativeEnv,audit]=clarius_png_mask_to_rf(pngMask,z,x,rfMeta,envYaml)
% Nearest-label mapping from full-frame MATLAB PNG export through ENV axes.
% Never interpolates labels linearly or stretches a PNG by RF array shape.
text=fileread(envYaml);
sz=regexp(text,'size:\s*\{\s*samples per line:\s*(\d+),\s*number of lines:\s*(\d+),\s*sample size:\s*(\d+)','tokens','once');
fs=regexp(text,'(?m)^sampling rate:\s*([-+\d.eE]+)\s*MHz','tokens','once');
pitch=regexp(text,'(?m)^\s*pitch:\s*([-+\d.eE]+)','tokens','once');
delay=regexp(text,'(?m)^delay samples:\s*(\d+)','tokens','once');
assert(~isempty(sz)&&~isempty(fs)&&~isempty(pitch)&&~isempty(delay),'Incomplete ENV geometry');
assert(str2double(sz{3})==1,'Expected uint8 ENV geometry');
h=str2double(sz{1});w=str2double(sz{2});sampleRate=str2double(fs{1})*1e6;
dz=rfMeta.sound_speed_mps/(2*sampleRate)*1000;
tokens=regexp(text,'\{\s*rx element:\s*([-+\d.eE]+),\s*tx element:\s*([-+\d.eE]+),\s*angle:\s*([-+\d.eE]+)','tokens');
assert(numel(tokens)==w && all(cellfun(@(t) abs(str2double(t{3}))<1e-9,tokens)),'Unsupported ENV lines');
envX=cellfun(@(t) str2double(t{1}),tokens)*str2double(pitch{1})/1000;
dx=median(diff(envX));assert(dx>0&&all(abs(diff(envX)-dx)<1e-8),'Nonuniform ENV');
assert(abs(x(1)-envX(1))<1e-8&&abs(x(end)-envX(end))<rfMeta.lateral_spacing_mm+1e-8,'RF/ENV lateral fields differ');
offset=rfMeta.sound_speed_mps/2*1000*(str2double(delay{1})/sampleRate-rfMeta.reported_delay_samples/rfMeta.sample_rate_Hz);
zRelativeEnv=z+offset;[X,Z]=meshgrid(x,zRelativeEnv);[hp,wp]=size(pngMask);
rows=((Z/dz+1)-.5)*hp/h+.5;cols=(((X-envX(1))/dx+1)-.5)*wp/w+.5;
mask=interp2(double(pngMask),cols,rows,'nearest',0)>.5;
audit=struct('png_size',[hp wp],'env_native_size',[h w], ...
    'rf_origin_relative_env_mm',offset,'env_spacing_mm',[dz dx], ...
    'mapping','Physical axes and full-frame imresize pixel centers; nearest labels');
end
