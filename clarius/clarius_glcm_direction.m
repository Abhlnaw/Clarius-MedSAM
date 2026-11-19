function [features,diagnostics,counts] = clarius_glcm_direction(q,levels,offset,properties)
% Exact masked symmetric GLCM; legacy default remains contrast/entropy.
% Homogeneity and energy follow scikit-image (squared denominator, sqrt ASM).
% NaNs exclude pixels; both endpoints of a pair must be valid in this patch.
arguments
    q (:,:) double
    levels (1,1) double {mustBeInteger,mustBeGreaterThanOrEqual(levels,2)}
    offset (1,2) double {mustBeInteger}
    properties (1,:) string {mustBeMember(properties,["Contrast","Entropy","Homogeneity","Energy","Correlation"])} = ["Contrast","Entropy"]
end
assert(any(offset~=0),'Offset cannot be zero');
assert(~any(isinf(q(:))),'Infinite quantized values are invalid');
finite=q(isfinite(q));
assert(all(finite>=1 & finite<=levels & finite==floor(finite)), 'Quantized values must be integer bins 1..levels or NaN');
[h,w]=size(q); dr=offset(1); dc=offset(2);
r=max(1,1-dr):min(h,h-dr); c=max(1,1-dc):min(w,w-dc);
counts=sparse(levels,levels); features=nan(1,numel(properties));
nPairs=0;
if ~isempty(r) && ~isempty(c)
    a=q(r,c); b=q(r+dr,c+dc); valid=isfinite(a)&isfinite(b);
    nPairs=nnz(valid);
    if nPairs
        counts=sparse(a(valid),b(valid),ones(nPairs,1),levels,levels);
        counts=counts+counts.';
        [i,j,n]=find(counts); p=n/sum(n);
        for k=1:numel(properties)
            switch properties(k)
                case "Contrast",features(k)=sum(p.*(i-j).^2);
                case "Entropy",features(k)=-sum(p.*log2(p));
                case "Homogeneity",features(k)=sum(p./(1+(i-j).^2));
                case "Energy",features(k)=sqrt(sum(p.^2));
                case "Correlation"
                    mi=sum(p.*i);mj=sum(p.*j);
                    vi=sum(p.*(i-mi).^2);vj=sum(p.*(j-mj).^2);
                    % Undefined for constant marginals; do not invent a 1.
                    if vi>1e-14 && vj>1e-14
                        features(k)=max(-1,min(1,sum(p.*(i-mi).*(j-mj))/sqrt(vi*vj)));
                    end
            end
        end
    end
end
diagnostics=struct('valid_pairs',nPairs,'symmetric_count_total',2*nPairs, ...
    'occupied_fraction',nnz(counts)/(levels*levels),'symmetric',true);
end
