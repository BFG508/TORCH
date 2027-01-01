function s = torchRestoreState(s, U, Q)
%TORCHRESTORESTATE Store torchFlatState columns back into a session.
s.state = U;
s.lam = [];
s.beta = [];
names = {'lam', 'beta'};
for k = 1:size(Q, 1)
    s.(names{k}) = Q(k, :);
end
if isfield(s, 'mesh')
    return;
end
s.state = torchGridOrder(U, s.config, 'restore');
if s.config.dimension > 1
    for k = 1:size(Q, 1)
        s.(names{k}) = reshape(torchGridOrder(Q(k, :), s.config, ...
            'restore'), s.config.counts_xyz(end:-1:1));
    end
end
end
