function text = torchEscapeXML(text)
%TORCHESCAPEXML Escape the reserved characters of XML attribute values.
from = {'&', '<', '>', '"'};
to = {'&amp;', '&lt;', '&gt;', '&quot;'};
for k = 1:4
    text = strrep(text, from{k}, to{k});
end
end
