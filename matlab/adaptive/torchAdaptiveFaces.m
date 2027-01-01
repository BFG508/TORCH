function [L, R, gl, gr, ql, qr] = torchAdaptiveFaces(M, U, Q, c, reconstruct)
%TORCHADAPTIVEFACES Primitive states on both sides of every subface.
g = torchGas(Q, c);
P = torchPrimitive(U, g);
left = max(M.left, 1);
right = max(M.right, 1);
L = P(:, left);
R = P(:, right);
ql = Q(:, left);
qr = Q(:, right);
gl = g;
gr = g;
if c.reactive
    gl = g(left);
    gr = g(right);
end
walls = {};
for k = 1:c.dimension
    r = M.ranges{k};
    for side = [-1, 1]
        ids = r(M.sides(r) == side);
        if isempty(ids)
            continue;
        end
        face = c.face_boundaries{2*k-1 + (side == 1)};
        if side == -1
            [L(:, ids), g, ql(:, ids)] = exterior(R, gr, qr, ids);
            if c.reactive
                gl(ids) = g;
            end
        else
            [R(:, ids), g, qr(:, ids)] = exterior(L, gl, ql, ids);
            if c.reactive
                gr(ids) = g;
            end
        end
        if strcmp(face.type, 'wall')
            walls{end+1} = {k, side, ids}; %#ok<AGROW>
        end
    end
end
if ~reconstruct || c.amr.order == 1
    return;
end
[~, dL, dR] = torchAdaptiveGradient(M, P, L, R);
L = L + dL;
R = R + dR;
% A wall reflects the reconstructed interior state, so mass, energy and
% species fluxes vanish exactly even on fine wall faces.
for w = 1:numel(walls)
    [k, side, ids] = walls{w}{:};
    if side == -1
        L(:, ids) = R(:, ids);
        L(k+1, ids) = -L(k+1, ids);
    else
        R(:, ids) = L(:, ids);
        R(k+1, ids) = -R(k+1, ids);
    end
end

    function [P, g, q] = exterior(states, gammas, fractions, ids)
        if isscalar(gammas)
            gammas = repmat(gammas, 1, numel(ids));
        else
            gammas = gammas(ids);
        end
        [P, g, q] = torchBoundaryGhost(states(:, ids), gammas, ...
            fractions(:, ids), face, k, side, c.reactive);
    end
end
