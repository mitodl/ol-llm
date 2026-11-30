### Changed

- The `memory` extra moves to `hindsight-client` 1.3 (was 1.2), following the deployed Hindsight server, which is on 1.3.0. ol-llm's memory backend behaves the same. An application that also calls the generated client directly sees `RecallRequest.tag_groups` typed as `KnowledgeSearchRequestTagGroupsInner` (was `MentalModelTriggerInputTagGroupsInner`), and list calls whose `limit` is above 1000 are trimmed to 1000 by the server instead of refused by the client (#106).
