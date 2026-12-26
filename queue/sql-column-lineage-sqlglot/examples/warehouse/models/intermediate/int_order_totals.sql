select
    e.order_id,
    sum(e.line_revenue) as items_revenue,
    sum(e.line_margin) as items_margin,
    count(*) as item_count
from int_order_items_enriched as e
group by e.order_id
