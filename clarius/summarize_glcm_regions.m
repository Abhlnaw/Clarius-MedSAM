function T=summarize_glcm_regions(result)
% One row per property/configuration/direction or explicit offset weighting.
% Window locations are equal-weight within a direction. Aggregate rows give
% each direction its prescribed weight regardless of its valid-window count.
records=cell(0,1);distances=result.offset_distances_mm(:);
for k=1:numel(result.configurations)
    c=result.configurations{k};nDirections=numel(distances);
    for f=1:numel(result.feature_names)
        values=reshape(c.feature_maps(:,:,:,f),[],nDirections);
        for d=1:nDirections
            s=clarius_weighted_stats(values(:,d),ones(size(values(:,d))));
            row=base_row(c,result.feature_names{f});row.Direction=string(result.direction_names{d});
            row.Weighting="within_direction_equal_windows";row.OffsetRow=result.offsets_row_col(d,1);
            row.OffsetCol=result.offsets_row_col(d,2);row.OffsetDistanceMm=distances(d);
            records{end+1,1}=finish(row,s,nnz(c.valid_pairs(:,:,d)>0),size(values,1));
        end
        for scheme=["equal","distance","inverse_distance"]
            switch scheme
                case "equal",dw=ones(nDirections,1);
                case "distance",dw=distances;
                case "inverse_distance",dw=1./distances;
            end
            weights=zeros(size(values));
            for d=1:nDirections
                finite=isfinite(values(:,d));n=nnz(finite);
                if n>0,weights(finite,d)=dw(d)/n;end
            end
            s=clarius_weighted_stats(values,weights);
            row=base_row(c,result.feature_names{f});row.Direction="AllDirections";row.Weighting=scheme;
            row.OffsetRow=NaN;row.OffsetCol=NaN;row.OffsetDistanceMm=NaN;
            row=finish(row,s,nnz(c.valid_pairs>0),numel(values));
            means=nan(nDirections,1);variances=zeros(nDirections,1);
            for d=1:nDirections
                ds=clarius_weighted_stats(values(:,d),ones(size(values(:,d))));
                means(d)=ds.mean;variances(d)=ds.std^2;
            end
            directionStats=clarius_weighted_stats(means,dw);
            row.BetweenDirectionStd=directionStats.std;
            supported=isfinite(means);
            if any(supported)
                row.WithinDirectionStdRms=sqrt(sum(dw(supported).*variances(supported))/sum(dw(supported)));
            end
            records{end+1,1}=row;
        end
    end
end
T=struct2table(vertcat(records{:}));
end

function row=base_row(c,property)
row=struct('Domain',string(c.domain),'Levels',c.levels,'WindowPL',c.window_pulse_lengths, ...
    'RequestedWindowMm',c.requested_window_mm,'ActualWindowMm',c.actual_window_mm, ...
    'WindowPixels',c.window_pixels(1),'Property',string(property));
end

function row=finish(row,s,supported,total)
row.Mean=s.mean;row.Std=s.std;row.ValidMeasurements=s.count;
row.PairSupportedMeasurements=supported;row.TotalMeasurements=total;
row.EffectiveMeasurements=s.effective_count;
row.BetweenDirectionStd=NaN;row.WithinDirectionStdRms=s.std;
row.UndefinedMeasurements=supported-s.count;
row.NormalizedMean=NaN;row.NormalizedStd=NaN;
if row.Property=="Contrast"
    row.NormalizedMean=s.mean/(row.Levels-1)^2;
    row.NormalizedStd=s.std/(row.Levels-1)^2;
end
row.Status="ok";
if s.count==0
    if supported==0,row.Status="no_valid_pairs";else,row.Status="undefined_property";end
end
end
