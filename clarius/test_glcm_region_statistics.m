function audit=test_glcm_region_statistics(outputPath)
arguments
    outputPath (1,:) char = ''
end
checks=0;properties=["Contrast","Homogeneity","Energy","Correlation"];
rng(42);q=randi(8,11,13);
for offset=[0 1;-1 0;-1 1;-1 -1;0 2]'
    [f,~,counts]=clarius_glcm_direction(q,8,offset',properties);
    expected=graycomatrix(q,'NumLevels',8,'GrayLimits',[1 8],'Offset',offset','Symmetric',true);
    assert(isequal(full(counts),expected));
    truth=graycoprops(expected,{'Contrast','Energy','Correlation'});
    [i,j]=ndgrid(1:8);p=expected/sum(expected(:));
    expectedFeatures=[truth.Contrast,sum(p(:)./(1+(i(:)-j(:)).^2)),sqrt(truth.Energy),truth.Correlation];
    assert(max(abs(f-expectedFeatures))<1e-12);checks=checks+1;
end
q(3:7,5:8)=NaN;
[f,~,counts]=clarius_glcm_direction(q,8,[0 1],properties);
manual=zeros(8);
for r=1:size(q,1)
    for c=1:size(q,2)-1
        a=q(r,c);b=q(r,c+1);
        if isfinite(a)&&isfinite(b),manual(a,b)=manual(a,b)+1;end
    end
end
assert(isequal(full(counts),manual+manual'));assert(all(isfinite(f)));checks=checks+1;
f=clarius_glcm_direction(ones(7),8,[0 1],properties);
assert(isequal(f(1:3),[0 1 1])&&isnan(f(4)));checks=checks+1;
f=clarius_glcm_direction(nan(7),8,[0 1],properties);assert(all(isnan(f)));checks=checks+1;
s=clarius_weighted_stats([1 3 NaN],[1 3 7]);
assert(abs(s.mean-2.5)<1e-12&&abs(s.std-sqrt(.75))<1e-12&&s.count==2);checks=checks+1;
s=clarius_weighted_stats([1 3],[0 0]);assert(isnan(s.mean)&&s.count==0);checks=checks+1;
failed=false;try,clarius_weighted_stats(1,-1);catch,failed=true;end
assert(failed);checks=checks+1;
% Four direction values with deliberately unequal window support.
c=struct('domain','Envelope','levels',8,'window_pulse_lengths',5,'requested_window_mm',1, ...
    'actual_window_mm',1.17,'window_pixels',[9 9], ...
    'feature_maps',reshape([1 NaN 2 2 3 3 4 4],2,1,4,1),'valid_pairs',ones(2,1,4));
fixture=struct('configurations',{{c}},'feature_names',{{'Contrast'}}, ...
    'offset_distances_mm',[1;1;sqrt(2);sqrt(2)],'offsets_row_col',[0 1;-1 0;-1 1;-1 -1], ...
    'direction_names',{{'Horizontal','Axial','DiagonalUpRight','DiagonalUpLeft'}});
T=summarize_glcm_regions(fixture);equal=T(T.Weighting=="equal",:);distance=T(T.Weighting=="distance",:);
assert(abs(equal.Mean-2.5)<1e-12&&abs(equal.Std-sqrt(1.25))<1e-12);checks=checks+1;
weights=[1 1 sqrt(2) sqrt(2)];weights=weights/sum(weights);mu=sum(weights.*(1:4));
assert(abs(distance.Mean-mu)<1e-12&&abs(distance.Std-sqrt(sum(weights.*((1:4)-mu).^2)))<1e-12);checks=checks+1;
assert(abs(distance.Std^2-distance.BetweenDirectionStd^2-distance.WithinDirectionStdRms^2)<1e-12);checks=checks+1;
assert(abs(distance.NormalizedMean-distance.Mean/49)<1e-12);checks=checks+1;
% Isotropic end-to-end masked ROI: constants, no artificial outside pairs.
env=ones(31)*2;roi=false(31);roi(7:25,7:25)=true;
result=clarius_glcm_physical(env,(0:30)'*.13,(0:30)*.13,'InputDomain','Envelope', ...
    'TransmitFrequencyHz',16e6,'Levels',[8 32],'WindowPulseLengths',[5 10], ...
    'Properties',properties,'RoiMask',roi);
assert(isequal(result.feature_names,cellstr(properties))&&numel(result.configurations)==8);checks=checks+1;
T=summarize_glcm_regions(result);assert(height(T)==8*4*7);checks=checks+1;
selected=T.Property=="Contrast"&T.ValidMeasurements>0;
assert(all(T.Mean(selected)==0)&all(T.Std(selected)==0));checks=checks+1;
assert(all(T.ValidMeasurements(T.Property=="Correlation")==0)&&all(T.Status(T.Property=="Correlation")=="undefined_property"));checks=checks+1;
assert(all(isnan(result.configurations{1}.quantized_image(~roi))));checks=checks+1;
result=clarius_glcm_physical(env,(0:30)'*.13,(0:30)*.13,'InputDomain','Envelope', ...
    'TransmitFrequencyHz',16e6,'Levels',8,'WindowPulseLengths',5,'Properties',properties, ...
    'Offsets',[0 2;-2 0;-2 2;-2 -2],'RoiMask',false(31));
T=summarize_glcm_regions(result);assert(all(T.ValidMeasurements==0));checks=checks+1;
assert(max(abs(result.offset_distances_mm-.26*[1;1;sqrt(2);sqrt(2)]))<1e-12);checks=checks+1;
% Same physical source/mask grid and a one-native-sample delay difference.
temporary=[tempname '.yml'];cleanup=onCleanup(@() delete(temporary));
text=sprintf('size: {samples per line: 9,number of lines: 9,sample size: 1 bytes}\nsampling rate: 3 MHz\ndelay samples: 0\n  pitch: 256.6666666666667\n');
for k=0:8,text=[text sprintf('  - {rx element: %d,tx element: %d,angle: 0 degrees}\n',k,k)];end
fid=fopen(temporary,'w');fprintf(fid,'%s',text);fclose(fid);
meta=struct('sound_speed_mps',1540,'lateral_spacing_mm',1540/6e6*1000,'reported_delay_samples',0,'sample_rate_Hz',3e6);
dz=meta.lateral_spacing_mm;mask=false(9);mask(3:6,2:7)=true;
[mapped,z,a]=clarius_png_mask_to_rf(mask,(0:8)'*dz,(0:8)*dz,meta,temporary);
assert(isequal(mapped,mask)&&a.rf_origin_relative_env_mm==0);checks=checks+1;
meta.reported_delay_samples=1;
[mapped,z]=clarius_png_mask_to_rf(mask,(0:8)'*dz,(0:8)*dz,meta,temporary);
assert(abs(z(1)+dz)<1e-12&&isequal(mapped(2:end,:),mask(1:end-1,:)));checks=checks+1;
audit=struct('tests_passed',checks,'properties',{cellstr(properties)}, ...
    'weighted_std','Population SD, excluding undefined property values','matlab_version',version);
if ~isempty(outputPath)
    fid=fopen(outputPath,'w');fprintf(fid,'%s',jsonencode(audit));fclose(fid);
end
fprintf('GLCM region statistics: %d checks passed\n',checks);
end
