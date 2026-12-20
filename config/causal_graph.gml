graph [
  directed 1
  node [
    id 0
    label "is_target_period"
  ]
  node [
    id 1
    label "support_tier"
  ]
  node [
    id 2
    label "service"
  ]
  node [
    id 3
    label "region"
  ]
  node [
    id 4
    label "severity"
  ]
  node [
    id 5
    label "case_domain"
  ]
  node [
    id 6
    label "amazon_internal_case"
  ]
  node [
    id 7
    label "handle_time_minutes"
  ]
  node [
    id 8
    label "sla_breached"
  ]
  node [
    id 9
    label "sla_compliance_pct"
  ]
  node [
    id 10
    label "first_response_minutes"
  ]
  node [
    id 11
    label "csat_score"
  ]
  node [
    id 12
    label "engineer_efficiency_score"
  ]
  node [
    id 13
    label "engineer_hygiene_score"
  ]
  node [
    id 14
    label "engineer_productivity_score"
  ]
  node [
    id 15
    label "queue_wait_minutes"
  ]
  node [
    id 16
    label "wip_minutes"
  ]
  node [
    id 17
    label "paa_minutes"
  ]
  node [
    id 18
    label "pma_minutes"
  ]
  node [
    id 19
    label "state_transition_count"
  ]
  node [
    id 20
    label "pma_to_wip_loops"
  ]
  edge [ source 1 target 0 ]
  edge [ source 1 target 7 ]
  edge [ source 1 target 8 ]
  edge [ source 1 target 11 ]
  edge [ source 2 target 0 ]
  edge [ source 2 target 7 ]
  edge [ source 2 target 8 ]
  edge [ source 2 target 11 ]
  edge [ source 3 target 0 ]
  edge [ source 3 target 7 ]
  edge [ source 4 target 0 ]
  edge [ source 4 target 7 ]
  edge [ source 4 target 8 ]
  edge [ source 4 target 11 ]
  edge [ source 5 target 0 ]
  edge [ source 5 target 7 ]
  edge [ source 5 target 8 ]
  edge [ source 5 target 11 ]
  edge [ source 6 target 0 ]
  edge [ source 6 target 7 ]
  edge [ source 0 target 7 ]
  edge [ source 0 target 8 ]
  edge [ source 0 target 9 ]
  edge [ source 0 target 10 ]
  edge [ source 0 target 11 ]
  edge [ source 0 target 12 ]
  edge [ source 0 target 13 ]
  edge [ source 0 target 14 ]
  edge [ source 0 target 15 ]
  edge [ source 0 target 16 ]
  edge [ source 0 target 17 ]
  edge [ source 0 target 18 ]
  edge [ source 0 target 19 ]
  edge [ source 0 target 20 ]
  edge [ source 7 target 8 ]
  edge [ source 7 target 9 ]
  edge [ source 7 target 11 ]
]
