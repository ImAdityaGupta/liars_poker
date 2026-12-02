"""Cancel the obsolete provider-managed copy on63415361, not direct SSH jobs."""
import json,time
from scripts.manage_old_research_transfer import client,BASE
from vastai.api.storage import cancel_copy
result=cancel_copy(client(),63415361)
(BASE/'obsolete_provider_copy_cancelled.json').write_text(json.dumps({'utc':time.time(),'instance':63415361,'result':result},indent=2))
print(json.dumps({'requested':True,'instance':63415361}))
