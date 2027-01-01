function F = torchFlux(kind, L, R, gl, gr, direction)
%TORCHFLUX Normal Euler flux of reconstructed primitive face states.
%   F = torchFlux('hllc'|'rusanov', L, R, gl, gr, direction)
%   L and R hold [rho; u_1..u_d; p] columns; direction selects the normal
%   velocity and the other velocities are tangential. gl and gr are scalar
%   or one value per face. Pure function, safe on parallel workers.
normal = direction + 1;
ul = L(normal, :);
ur = R(normal, :);
cl = sqrt(gl .* L(end, :) ./ L(1, :));
cr = sqrt(gr .* R(end, :) ./ R(1, :));
switch kind
    case 'rusanov'
        UL = torchConservative(L, gl);
        UR = torchConservative(R, gr);
        speed = max(abs(ul) + cl, abs(ur) + cr);
        F = 0.5 * (physicalFlux(L, UL, normal) ...
            + physicalFlux(R, UR, normal) - speed .* (UR - UL));
    case 'hllc'
        % Toro's HLLC with Davis bounds. The contact speed lies strictly
        % between them, so its sign selects the only contributing side.
        sl = min(ul - cl, ur - cr);
        sr = max(ul + cl, ur + cr);
        ml = L(1, :) .* (sl - ul);
        mr = R(1, :) .* (sr - ur);
        star = (R(end, :) - L(end, :) + ul .* ml - ur .* mr) ./ (ml - mr);
        right = star < 0;
        P = L;
        P(:, right) = R(:, right);
        gamma = gl;
        if ~isscalar(gl)
            gamma(right) = gr(right);
        end
        m = ml;
        m(right) = mr(right);
        s = sl;
        s(right) = sr(right);
        factor = m ./ (s - star);
        % A supersonic face keeps the plain upwind flux.
        s(~right) = min(s(~right), 0);
        s(right) = max(s(right), 0);
        U = torchConservative(P, gamma);
        F = physicalFlux(P, U, normal);
        energy = U(end, :) ./ P(1, :) ...
            + (star - P(normal, :)) .* (star + P(end, :) ./ m);
        P(1, :) = 1;
        P(normal, :) = star;
        P(end, :) = energy;
        F = F + s .* (factor .* P - U);
    otherwise
        error('TORCH:Flux', 'Unknown flux: %s', kind);
end
end

function F = physicalFlux(P, U, normal)
F = U .* P(normal, :);
F(normal, :) = F(normal, :) + P(end, :);
F(end, :) = F(end, :) + P(normal, :) .* P(end, :);
end
