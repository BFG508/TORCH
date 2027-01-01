function [U, Q] = torchFlatState(s)
%TORCHFLATSTATE Session arrays as x-fastest (or leaf-ordered) columns.
%   U is [components, cells]; Q stacks lambda and beta rows when present.
if isfield(s, 'mesh')
    U = s.state;
    Q = [s.lam; s.beta];
else
    shape = [1, s.config.counts_xyz(end:-1:1)];
    U = torchGridOrder(s.state, s.config, 'flatten');
    Q = [];
    for name = {'lam', 'beta'}
        if ~isempty(s.(name{1}))
            Q = [Q; torchGridOrder(reshape(s.(name{1}), shape), ...
                s.config, 'flatten')]; %#ok<AGROW>
        end
    end
end
if isempty(Q)
    Q = zeros(0, size(U, 2));
end
end
