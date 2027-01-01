function [out, Qout, boundary, source] = torchAdvance(rhs, U, Q, dt)
%TORCHADVANCE SSPRK2 with a first-order fallback on lost positivity.
%   rhs(U, Q, firstOrder) returns the rates of U and rho*Q, the outward
%   boundary flux and the integrated source. Raises TORCH:Positivity when
%   neither reconstruction yields a physical state.
conserved = U(1, :) .* Q;
for firstOrder = [false, true]
    [k1, q1, b1, s1] = rhs(U, Q, firstOrder);
    stage = U + dt * k1;
    if ~torchPhysicalState(stage)
        continue;
    end
    stageQ = (conserved + dt * q1) ./ stage(1, :);
    if ~bounded(stageQ)
        continue;
    end
    stageQ = max(0, min(1, stageQ));
    [k2, q2, b2, s2] = rhs(stage, stageQ, firstOrder);
    out = 0.5 * (U + stage + dt * k2);
    if ~torchPhysicalState(out)
        continue;
    end
    Qout = 0.5 * (conserved + stage(1, :) .* stageQ + dt * q2) ./ out(1, :);
    if ~bounded(Qout)
        continue;
    end
    Qout = max(0, min(1, Qout));
    boundary = 0.5 * dt * (b1 + b2);
    source = 0.5 * dt * (s1 + s2);
    return;
end
error('TORCH:Positivity', 'Finite-volume update lost positivity');
end

function yes = bounded(Q)
yes = all(isfinite(Q(:)) & Q(:) >= -1e-12 & Q(:) <= 1 + 1e-12);
end
