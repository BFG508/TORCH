function torchWriteCase(path, case_)
%TORCHWRITECASE Save a portable TORCH case as JSON.
%   Per-axis values stay JSON lists in 1D, as spec/case.md requires.
for key = {'cells', 'lengths', 'origins'}
    if isfield(case_, key{1})
        case_.(key{1}) = num2cell(case_.(key{1}));
    end
end
if isfield(case_, 'template') && isfield(case_.template, 'velocities')
    case_.template.velocities = num2cell(case_.template.velocities);
end
torchAtomicText(path, jsonencode(case_));
end
