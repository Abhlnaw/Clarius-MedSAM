function report=batch_glcm_region_statistics(jobPath,outputPath,options)
% Characterize frozen reference/predicted ROIs; NO segmentation or CNN.
arguments
    jobPath (1,:) char
    outputPath (1,:) char
    options.Levels (1,:) double = [8 16 32 64]
    options.WindowPulseLengths (1,:) double = [5 10 20]
    options.IsoSpacingMm (1,:) double = .13
    options.OffsetSteps (1,:) double {mustBeInteger,mustBePositive} = 1
    options.OverlapFraction (1,1) double = .80
end
document=jsondecode(fileread(jobPath));jobs=document.jobs;
if ~isfolder(outputPath),mkdir(outputPath);end
allTables=cell(0,1);failures=cell(0,1);audits=cell(0,1);
for k=1:numel(jobs)
    job=jobs(k);
    try
        [rf,z,x,meta]=read_clarius_rf_physical(job.raw,job.metadata_yml);
        assert(strcmp(meta.timestamp_raw,job.timestamp_raw),'RF timestamp changed');
        saved=load(job.roi_mat,'masks');masks=saved.masks;
        if isstruct(masks),masks=num2cell(masks);end
        % The same image-wide amplitude/quantization is used for every ROI.
        envelope=abs(hilbert(rf));
        for r=1:numel(masks)
            roi=masks{r};[nativeMask,zEnv,registration]=clarius_png_mask_to_rf(logical(roi.mask),z,x,meta,job.env_yaml);
            for spacing=options.IsoSpacingMm
                for step=options.OffsetSteps
                    result=clarius_glcm_physical(envelope,zEnv,x,'InputDomain','Envelope', ...
                        'TransmitFrequencyHz',meta.transmit_frequency_Hz,'RoiMask',nativeMask, ...
                        'Levels',options.Levels,'WindowPulseLengths',options.WindowPulseLengths, ...
                        'IsoSpacingMm',spacing,'OverlapFraction',options.OverlapFraction, ...
                        'Offsets',step*[0 1;-1 0;-1 1;-1 -1], ...
                        'Properties',["Contrast","Homogeneity","Energy","Correlation"]);
                    T=summarize_glcm_regions(result);n=height(T);
                    T.Case=repmat(string(job.id),n,1);T.Exam=repmat(string(job.exam),n,1);
                    T.Region=repmat(string(roi.name),n,1);T.IsoSpacingMm=repmat(spacing,n,1);
                    T.OffsetStep=repmat(step,n,1);T.PngRoiPixels=repmat(nnz(roi.mask),n,1);
                    T.IsotropicRoiPixels=repmat(nnz(result.roi_isotropic),n,1);
                    if ~any(roi.mask(:)),T.Status(:)="empty_roi";end
                    allTables{end+1,1}=T;
                    audits{end+1,1}=struct('case',job.id,'region',roi.name,'spacing_mm',spacing, ...
                        'offset_step',step,'registration',registration,'resampling',result.resampling, ...
                        'envelope_min',result.envelope_min,'envelope_max',result.envelope_max, ...
                        'png_roi_pixels',nnz(roi.mask),'isotropic_roi_pixels',nnz(result.roi_isotropic));
                end
            end
            fprintf('Measured %d/%d %s ROI %s\n',k,numel(jobs),job.id(1:3),roi.name);
        end
        % Incremental summaries keep long full-dataset runs reviewable.
        writetable(vertcat(allTables{:}),fullfile(outputPath,'measurements.csv'));
    catch error
        failures{end+1,1}=struct('case',job.id,'message',error.message,'identifier',error.identifier);
        fprintf(2,'FAILED %s: %s\n',job.id,error.message);
    end
end
report=struct('cases_requested',numel(jobs),'failures',{failures},'options',options, ...
    'properties',{{'contrast','homogeneity','energy','correlation'}}, ...
    'statistics','Mean and descriptive population SD across local windows; pooled rows weight directions explicitly', ...
    'weighting','equal; physical offset distance; inverse physical offset distance. No amplitude weighting.', ...
    'convention','Homogeneity: 1/(1+delta^2); energy: sqrt(sum(P^2)); constant correlation: NaN', ...
    'roi_policy','Both pair endpoints must be in ROI; full-image quantization shared across ROIs; minimum 50% ROI patch support', ...
    'creates_segmentation',false,'matlab_version',version,'audit',{audits});
write_json(fullfile(outputPath,'report.json'),report);
if ~isempty(allTables)
    T=vertcat(allTables{:});save(fullfile(outputPath,'measurements.mat'),'T','report','-v7');
end
assert(isempty(failures),'One or more cases failed; inspect report.json');
end

function write_json(path,value)
fid=fopen(path,'w');assert(fid~=-1);cleanup=onCleanup(@() fclose(fid));fprintf(fid,'%s',jsonencode(value));
end
