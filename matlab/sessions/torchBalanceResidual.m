function residual = torchBalanceResidual(s)
%TORCHBALANCERESIDUAL Integral change plus outward flux minus sources.
%   Zero up to roundoff for any sequence of conservative steps.
residual = torchSessionIntegral(s) - s.initial_integral ...
    + s.boundary_integral - s.source_integral;
end
