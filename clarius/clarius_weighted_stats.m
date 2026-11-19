function s=clarius_weighted_stats(values,weights)
% Descriptive population spread, not an unbiased estimate or standard error.
arguments
    values double
    weights double
end
assert(isequal(size(values),size(weights)),'Values/weights must match');
assert(all(isfinite(weights(:)))&&all(weights(:)>=0),'Weights must be finite and nonnegative');
valid=isfinite(values)&weights>0;v=values(valid);w=weights(valid);
s=struct('mean',NaN,'std',NaN,'count',numel(v),'weight_sum',sum(w),'effective_count',0);
if isempty(v),return;end
w=w/sum(w);s.mean=sum(w.*v);s.std=sqrt(sum(w.*(v-s.mean).^2));
s.effective_count=1/sum(w.^2);
end
