function throws(action, fragment)
%THROWS Assert that an action fails with a message containing fragment.
message = '';
try
    action();
catch ME
    message = ME.message;
end
assert(~isempty(message), 'Expected an error containing "%s"', fragment);
assert(~isempty(strfind(lower(message), lower(fragment))), ...
    'Expected "%s" in: %s', fragment, message); %#ok<STREMP>
end
