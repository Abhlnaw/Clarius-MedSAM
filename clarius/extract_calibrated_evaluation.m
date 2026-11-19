function extract_calibrated_evaluation(jobPath,outputPath,limit)
% Feature extraction and physical mapping only. Reference masks are NOT read.
arguments
    jobPath (1,:) char
    outputPath (1,:) char
    limit (1,1) double = Inf
end
document=jsondecode(fileread(jobPath));jobs=document.jobs;
if ~isfolder(outputPath),mkdir(outputPath);end
for index=1:min(limit,numel(jobs))
    job=jobs(index);destination=fullfile(outputPath,[job.id '.mat']);
    if isfile(destination),fprintf('Cached %s\n',job.id(1:3));continue;end
    [rf,z,x,rfMeta]=read_clarius_rf_physical(job.raw,job.metadata_yml);
    env=env_geometry(job.env_yaml);
    % Clarius defines delay samples as leading samples before valid data.
    % Express RF depth relative to the first stored ENV sample, rather than
    % silently treating different leading delays as identical origins.
    delayDifference_mm=1540/2*1000*(rfMeta.reported_delay_samples/rfMeta.sample_rate_Hz-env.delay/env.fs);
    z=z-delayDifference_mm;
    assert(abs(x(1)-env.x(1))<1e-8 && abs(x(end)-env.x(end))<.13, ...
        'RF/ENV lateral fields of view differ');
    image=double(imread(job.clean_image));if ndims(image)==3,image=mean(image(:,:,1:3),3);end
    [hp,wp]=size(image);assert(isequal([hp wp],double(job.shape_hw(:)')),'Reference-image grid differs');
    image=(image-min(image(:)))/max(max(image(:))-min(image(:)),eps);
    saved=load(job.parent_mat,'parent');assert(isequal(size(saved.parent),[hp wp]));
    configurations=cell(0,1);
    settings=[32 10;64 5];
    for setting=1:2
        result=clarius_glcm_physical(rf,z,x,'TransmitFrequencyHz',rfMeta.transmit_frequency_Hz, ...
            'Levels',settings(setting,1),'WindowPulseLengths',settings(setting,2));
        z_iso=result.zIso_mm;x_iso=result.xIso_mm;
        [X,Z]=meshgrid(x_iso,z_iso);
        % Exact full-frame imresize pixel-center transform, followed by the
        % native ENV physical-coordinate transform. No shape-only RF resizing.
        row=(((Z-env.z0)/env.dz+1)-.5)*hp/env.h+.5;
        col=(((X-env.x(1))/env.dx+1)-.5)*wp/env.w+.5;
        gray_iso=interp2(image,col,row,'linear',0);
        parent_iso=interp2(double(saved.parent),col,row,'nearest',0)>.5;
        [hi,wi]=size(parent_iso);
        pngZ=env.z0+(((1:hp)-.5)*env.h/hp-.5)*env.dz;
        pngX=env.x(1)+(((1:wp)-.5)*env.w/wp-.5)*env.dx;
        [XP,ZP]=meshgrid(pngX,pngZ);
        valid=XP>=x_iso(1)-.065 & XP<=x_iso(end)+.065 & ZP>=z_iso(1)-.065 & ZP<=z_iso(end)+.065;
        projection_index=uint32(interp2(x_iso,z_iso,reshape(1:hi*wi,hi,wi), ...
            min(max(XP,x_iso(1)),x_iso(end)),min(max(ZP,z_iso(1)),z_iso(end)),'nearest',0));
        projection_index(~valid)=0;
        for domain=1:2
            c=result.configurations{domain};maps=nan(hi,wi,8,'single');names=cell(1,8);
            for feature=1:2
                for direction=1:4
                    channel=(feature-1)*4+direction;
                    values=c.feature_maps(:,:,direction,feature);
                    if feature==1,values=values/(c.levels-1)^2;end
                    maps(:,:,channel)=single(interp2(c.x_centers_mm,c.z_centers_mm,values,X,Z,'linear',NaN));
                    names{channel}=['physical_glcm_' result.direction_names{direction} '_' result.feature_names{feature}];
                end
            end
            configurations{end+1,1}=struct('name',sprintf('%s_L%d_PL%d',lower(c.domain),c.levels,c.window_pulse_lengths), ...
                'maps',maps,'feature_names',{names},'window_pixels',c.window_pixels,'actual_window_mm',c.actual_window_mm);
        end
    end
    configs=[configurations{:}];
    registration=struct('rf_spacing_mm',[rfMeta.axial_spacing_mm rfMeta.lateral_spacing_mm], ...
        'env_spacing_mm',[env.dz env.dx],'equal_acquisition_delay',abs(delayDifference_mm)<1e-9, ...
        'rf_origin_relative_env_mm',-delayDifference_mm,'source_rf_timestamp',job.timestamp_raw, ...
        'rf_source',rfMeta,'env_source',job.env_yaml,'geometry','Metadata axes plus MATLAB imresize pixel-center mapping', ...
        'references_read_for_features',false);
    save(destination,'configs','gray_iso','parent_iso','projection_index','z_iso','x_iso','registration','-v7');
    fprintf('Calibrated %d/%d %s\n',index,numel(jobs),job.id(1:3));
end
end

function geometry=env_geometry(path)
text=fileread(path);
sizeToken=regexp(text,'size:\s*\{\s*samples per line:\s*(\d+),\s*number of lines:\s*(\d+),\s*sample size:\s*(\d+)','tokens','once');
assert(~isempty(sizeToken)&&str2double(sizeToken{3})==1,'Expected native uint8 ENV metadata');
geometry.h=str2double(sizeToken{1});geometry.w=str2double(sizeToken{2});
fs=regexp(text,'(?m)^sampling rate:\s*([-+\d.eE]+)\s*MHz','tokens','once');
pitch=regexp(text,'(?m)^\s*pitch:\s*([-+\d.eE]+)','tokens','once');
delay=regexp(text,'(?m)^delay samples:\s*(\d+)','tokens','once');
assert(~isempty(fs)&&~isempty(pitch)&&~isempty(delay),'Incomplete ENV calibration');
geometry.fs=str2double(fs{1})*1e6;geometry.dz=1540/(2*geometry.fs)*1000;
geometry.delay=str2double(delay{1});geometry.z0=0;
tokens=regexp(text,'\{\s*rx element:\s*([-+\d.eE]+),\s*tx element:\s*([-+\d.eE]+),\s*angle:\s*([-+\d.eE]+)','tokens');
assert(numel(tokens)==geometry.w,'ENV line geometry count differs');
angles=cellfun(@(t) str2double(t{3}),tokens);assert(all(abs(angles)<1e-9),'Steered ENV unsupported');
geometry.x=cellfun(@(t) str2double(t{1}),tokens)*str2double(pitch{1})/1000;
geometry.dx=median(diff(geometry.x));assert(geometry.dx>0&&all(abs(diff(geometry.x)-geometry.dx)<1e-8),'Nonuniform ENV grid');
end
