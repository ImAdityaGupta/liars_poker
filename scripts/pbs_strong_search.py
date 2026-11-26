"""Search budgets shared by collection, query labels and deployment.

The caller supplies a maximum budget; timing/smoke calls can cap it explicitly.
No generic deep-solve cap silently overrides the region's requested effort.
"""
from scripts.pbs_broad_avg import BroadSearch
from scripts.pbs_selective_search import SelectiveSearch


def scheduled_updates(last):
    return 4096 if last < 23 else 2048 if last < 48 else 512


class StrongSchedule:
    def budget(self, last, updates):
        return min(updates, scheduled_updates(last))

    def solve(self, last, actor, x, y, updates, *args, **kwargs):
        # BroadSearch's specialised two-ply path otherwise bypasses budget().
        return super().solve(last, actor, x, y, self.budget(last, updates), *args, **kwargs)


class StrongBroadSearch(StrongSchedule, BroadSearch):
    pass


class StrongSelectiveSearch(StrongSchedule, SelectiveSearch):
    pass
