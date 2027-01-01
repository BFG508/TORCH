function outputs = torchParallelMap(fun, nout, arguments, count, workers)
%TORCHPARALLELMAP Evaluate independent jobs, serially or on a pool.
%   outputs{k} is the cell of nout results of fun(args{:}), where
%   args = arguments(k). At most `workers` jobs are live and results keep
%   their order, so they do not depend on the worker count.
outputs = cell(1, count);
if workers == 1 || count == 1
    for k = 1:count
        args = arguments(k);
        [outputs{k}{1:nout}] = fun(args{:});
    end
    return;
end
pool = torchWorkers(workers);
futures = cell(1, count);
try
    for k = 1:count
        if k > workers
            [outputs{k-workers}{1:nout}] = fetchOutputs(futures{k-workers});
            futures{k-workers} = [];
        end
        args = arguments(k);
        futures{k} = parfeval(pool, fun, nout, args{:});
    end
    for k = max(1, count-workers+1):count
        [outputs{k}{1:nout}] = fetchOutputs(futures{k});
        futures{k} = [];
    end
catch ME
    for k = 1:count
        if ~isempty(futures{k})
            cancel(futures{k});
            wait(futures{k});
        end
    end
    rethrow(ME);
end
end
