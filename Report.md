Clément Malige

# Data Analysis of a Cisco Network using

# Machine Learning algorithms.

**SUBJECT**
You will develop in python ML algorithms using Cisco data.
Once having done community detection and clustering code with successful results, you will
search for optimisation and performance improvements and demonstrate it in practice. In this
task you can envisage different libraries, langages, etc ...


## 1. Subject Analysis

During the first session we started by analysing the subject and taking a first glance at the
database we are going to use through out this entire project.

In the webpage of this dataset we can read the content of the data :
« What do the instances in this dataset represent? Directed edges, communications (TCP and
UDP), among hosts (IPs). ». This means our goal will be to apply ML algorithms to this dataset in
order to detect edges and maybe analyse communication.
This first webpage also emphasises on an other point : « Please see the README. », so after
downloading the complete folder we started exploring the different files and especially the
README file containing the description of each data file : what the represent, the duration they
cover and how to interpret the structure of the data into edges and communications.

Once having taken in account the different informations contained in the dataset we will be
working on we decided to fix a bit more the environment of our project.
We will be developing a python tool allowing us to analyse Cisco networks using different ML
algorithm and compare those algorithms.

## 2. Detection Algorithm Exploration

Our next reflex was to explore a bit more in ML algorithms that could help us do community
detection and clustering.
To implement any of the machine learning algorithms we will use the **networkx** library. This library
is designed to create, analyse, and visualise complex networks and graphs. In our case networkx
is particularly useful for implementing community detection algorithms, such as Girvan-Newman,
which was employed in analysing a Cisco network dataset.

### A. Girvan-Newman Algorithm

The Girvan-Newman algorithm identifies communities by progressively removing edges with the
highest edge betweenness centrality, which measures how often an edge appears on the shortest
paths between nodes. In NetworkX, this algorithm is implemented through the girvan_newman
function. To use it, we pass the graph G to this function, which returns a series of partitions
representing the hierarchical structure of the graph. Each partition can be evaluated to determine
the optimal community structure based on a specific metric.

### B. Label Propagation Algorithm

The label propagation algorithm is a community detection method that assigns labels to nodes
based on their neighbours. In NetworkX, this can be performed using
label_propagation_communities function. The function returns communities as sets of nodes after
labels stabilise. This algorithm is non-deterministic due to its reliance on a random process,
making it particularly useful for large-scale graphs where speed is a priority. It does not require
informations about the number of communities, making it well adapted for exploratory analysis.

### C. Louvain Algorithm

The Louvain algorithm is a popular community detection method used for large networks. It
optimises modularity, a measure of the strength of division of a network into communities, by
iteratively grouping nodes into communities and forming a new graph based on these
communities. The process is repeated until modularity gain is negligible. In NetworkX, it can be
implemented using community_louvain.best_partition. The algorithm is efficient and scales well
with large graphs, making it a practical choice for complex networks.


### D. Spring Layout

The spring layout is a graph visualisation technique based on physical simulations. Nodes are
treated as repelling particles, while edges act like springs pulling connected nodes together. This
results in an aesthetically pleasing visualisation where related nodes cluster, and unrelated nodes
are spaced apart. The spring_layout function in NetworkX uses the Fruchterman-Reingold
algorithm to compute these positions, providing an intuitive way to observe graph structures.

## 3. Ground Truth

### A. General

In the context of analysing the Cisco network database, ground truth refers to the pre-existing or
validated information about the structure, relationships, or communities within the network.
For example, if a ground truth file defines that devices A, B, and C belong to VLAN 10, this serves
as a reference for verifying network clustering results.

So we will try and explore ground truth to be able to validate our results using the detection
algorithms. To do so we will use the file « read_gt.py » given when downloading the dataset.

The file maps identifiers (e.g., "g21\t32\t40\t3p17-1", "1p6-1") to numeric values (1, 2505, etc.).
These mappings could indicate nodes assigned to groups, with the numeric values representing
group IDs.

Identifiers like "g21\t1\t20\t1p17-1" and "3p17-1" likely represent nodes, potentially including a
hierarchical or structured naming convention. For instance:

- g21 might indicate a specific network or subnetwork.
- 1p17-1 could denote a node or device with additional metadata.

The ground truth data assigns each node to one group, providing a reference for tasks such as
clustering or community detection.

#### Example of Ground Truth output.


### B. First Test

In our first test on a file we have that some groups contain a large number of nodes, such as
2505, while others (like 1, 2, etc.) might have smaller memberships. This uneven distribution
suggests heterogeneity in group sizes, common in hierarchical or role-based network
configurations. Moreover identifiers like 1p17-1 appear multiple times, all mapped to the same
group (2505), indicating nodes that share common group memberships. Some identifiers include
numeric values with prefixes like p6-1 or p17-1. These could represent specific device roles,
VLANs, or policies in the Cisco network.

**What informations to extract :**

1. Number of Groups:
    - Count the unique numeric group IDs to determine the total number of groups.
2. Node Distribution Across Groups:
    - Compute a histogram of group sizes to understand how nodes are distributed among
       groups.
    - Identify the largest and smallest groups, which may represent key clusters or outliers.
3. Community Detection Validation:
    - Use the ground truth to validate clustering or community detection algorithms by comparing
       detected clusters with these pre-defined groups.
4. Anomaly Detection:
    - Identify nodes that deviate from expected patterns, such as nodes belonging to unusually
       small groups or isolated identifiers.

**Ideas :**

- Calculate metrics such as the number of groups, size of each group, and a histogram of group
    sizes.
- Create a bar chart or pie chart to represent group sizes visually.
- Use network graphs to show the relationships between nodes and their group memberships.

### C. Ground Truth Metrics

Lets start by allowing the user to get the ground truth statistics on the file he is working on. This
means providing the user with a number of groups, the size of each groups and an histogram of
those groups.

So the input would be of format :
gt_to_nodes = {
1: {"node1", "node2", "node3"},
2: {"node4", "node5"},
3: {"node6"},
4: {"node7", "node8", "node9", "node10"}
}

And an output of :
{
"num_groups": 4,
"group_sizes": {1: 3, 2: 2, 3: 1, 4: 4},
"histogram": Counter({3: 1, 2: 1, 1: 1, 4: 1})
}

We then try and display the histogram as the output of the endpoint using a visualisation
framework.


## 4. Implementation

### A. First Implementation

We decided to do a quick first implementation of the algorithm we encountered in order to get a
first feeling with the data. For this first implementation we decided to work with the community
detection algorithm called Girvan-Newman.
To have a good start we decided to directly set up a GitHub project (https://github.com/
malclement/MLDataAnalysis/branches). For this project we will be using python (3.11.5) therefore
when creating the project we selected the option to create a gitignore file specific to this
language. The next step of configuration where just classical python setup, using a virtual
environment as well as a linter, here common to all developers using a pylintrc configuration file
that creates web-hooks to a common configuration. The usage of the linter is enforced by the pre-
commit python library that runs the linter on every commit made. We made a first branch to
contain the logic of this first algorithm and cloned the repository on our machines. In order to have
a structure project we added the database folder inside the repository and added its path to the
gitignore. Our base is now compete and in order to keep an organised structure the code
containing the community detection logic will be stored in a folder of the same name.

When looking deeper into the files given in the dataset folder we discovered two python files
containing a lot of interesting resources, mainly being functions to read the db properly. This was
really useful in implementing the algorithm. Using those files we got a function allowing us to read
edges and the ports present in an edge file.

For the algorithm part we discovered the library networkx that already contains a Girvan-Newman
function that we can use directly on the output of the edges detection.
We first tried to run our implementation on a large file, but this lead us to wait quite a long time,
not knowing if it was just long or in some kind of infinity loop. To have our mind fixed we chose a
smaller dataset. This time the runtime was almost instantaneous leading us to think that the
process was just really long in the first case.


Output :
Detected communities: (['1', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '2', '20', '21', '22',
'23', '24', '25', '26', '27', '28', '29', '3', '30', '31', '32', '33', '34', '35', '36', '37', '38', '39', '4', '40',
'41', '42', '43', '44', '45', '46', '47', '48', '49', '5', '50', '51', '6', '7', '8', '9'], [’52'])

In this output we can see that the algorithm detected two communities :

- ['1', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '2', '20', '21', '22', '23', '24', '25', '26',
'27', '28', '29', '3', '30', '31', '32', '33', '34', '35', '36', '37', '38', '39', '4', '40', '41', '42', '43', '44',
'45', '46', '47', '48', '49', '5', '50', '51', '6', '7', '8', ‘9']
- [’52’]

We may check later if this result is coherent with the output of other algorithms on the same
dataset. The other key point raised is that the runtime might be quite long for this problem and
that since our goal is to compare algorithm and their performance, those runtime will tend to
raise. Therefore our next part will be dealing with the first step of implementation in order to
deploy of project on a cloud instance.

### B. Cloud Structure

Our goal in this part is to have a project early deployable online. For this we thought about using
docker and deploy a container into an AWS Server. In this container a backend structure using
FastAPI will allow us to create endpoints to trigger the run of an algorithm. We can imagine saving
the results into an S3 bucket.

For now let’s start by implementing the template FastAPI structure. We first add the package to
the requirements then in the main python file we create a FastAPI app and the first root endpoint
and health check endpoint. We chose FastAPI because we are already formed on this but also
because of how easy it is to implement it. Moreover since our project will not be in real production
state at any point we don’t prioritise large scalability and stability that Django could offer.

For the root endpoint we add an html file in a template repository. We will render this html file
whenever someone accesses the root endpoint and this will be the homepage of our project.
In a first time, the automatic documentation available at « /docs » will be used as visual interface
to trigger the endpoints.

We now are missing a Dockerfile as well as a docker-compose file. We quickly set up those file to
trigger the FastAPI app and run it using uvicorn. The container is set to use the port 8000 for
connection.


### C. Frontend

Even if we have the base structure for the backend, we can not run any algorithm from the web
interface yet. For ease of development we will run the project under docker (not deployed yet to
not spent money).
The goal here is to be able to easily run a chosen algorithm from the localhost server. The idea is
not to have a complete dashboard but more to use the automatic documentation as the visual
interface. To do so we created a new endpoint that would trigger the run of an algorithm. To be
easily configurable, we also define to enumeration using the Enum python library. This allows to
have the possible algorithm and the file type shown as a dropdown in the automatic
documentation.


The visualisations seen on the previous step cannot be generated using the automatic
documentation visual interface. This is because it cannot display HTML content in a visual way.
If we try and do so we end up with the following result :

In order to bypass this issue it is possible to directly access the url from a navigator but this can
get pretty long when running multiple tests on algorithms. Moreover, since we need the selection
of the file to work on, the urls can get quite long.

In order to address this issue we need to improve our front end interface. The idea is to add
buttons that will redirect to then desired endpoint. This can be done by simply dealing with the
redirection inside the html file we already have for the homepage.

Note that in the same time we added more file path possibility for testing purposes.

We also added a button to redirect to the documentation for simplicity of use as well as a health
button that does not redirect to an other page but rather open a small json pop up avoiding a
redirection for such a little task.


### D. Running

The API, built using FastAPI, provides several endpoints for tasks such as ground truth analysis,
community detection, and network visualisation. One of the key endpoints is /community/
{algorithm}, which enables the execution of community detection algorithms on datasets. This
endpoint is accessible via a GET request. The URL includes the {algorithm} parameter,
representing the algorithm to be used, which must be specified as a valid value from the
CommunityAlgorithm enumeration. An optional query parameter, file_size, determines the dataset
size to be used in the computation. If this parameter is not provided, the default value is
FileSize.SMALL_2D. The request invokes the run_community_service function, which applies the
specified algorithm to the dataset and returns the results as a JSON object. This output includes
metrics and identified communities.

The API relies on several logic functions called services. Each of the services would represent a
different logic group with key differentiation points. This allows us to keep files shorter and easier
to read.
The run_community_service function executes the specified community detection algorithm. Its
two arguments are algorithm, which determines the method to apply, and file_size, which
specifies the dataset size.
Another important function is ground_truth_service, which processes ground truth files to create
mappings of nodes to groups and groups to nodes. This function takes the file_size parameter to
select the appropriate dataset. It supports both plain text and gzip-compressed files, parsing
each line to map node IDs to group IDs and storing the relationships in two dictionaries: node_gt,
which maps nodes to group IDs, and gt_to_nodes, which maps group IDs to sets of nodes.

For visual representations, the display_histogram_service function generates a histogram based
on ground truth data, taking file_size as an input to specify the dataset. Its output is an HTML
response containing a histogram that illustrates the distribution of nodes across groups. Similarly,
the visualization_service function produces an interactive visualisation of the network. It also uses


the file_size argument to choose the dataset and returns an HTML response displaying the
visualisation.

### E. Cloud Implementation

### Heroku

Let’s make a first deployment of this app on the cloud. To do so we will first use a very simple and
effective way using the cloud provider Heroku.
The first step is to adapt our docker file and create a bash script to run the server.
In the docker file we add the call to the script start.sh and make sure to have execution
authorisation with chmod.

And our script is a simple line to start the server on the default authorised port in the cloud
architecture.

Now we create an app on Heroku and choose to deploy it on European servers.


Once done we can open a terminal and login to the Heroku CLI.
This deployment method is really practical because of the following step. Indeed, to finalise the
deployment we simply need to push our docker container to our app and heroku will store it in
container registry. Finally a simple line to publish this container is needed and our app is
accessible using HTTPS protocols.

We could sum up our architecture in the following :

Users’ Devices -> DNS/CDN -> Heroku Router -> Backend API
[Laptop/Mobile] [Custom Domain] [FastAPI Docker] [Logic Processing]

Monitoring:
[Heroku Dashboard] -> Application Layer

We can now access the latest docker push version of our project using the following url :

https://ml-analysis-751e2972b3a3.herokuapp.com

Let’s note that we can monitor the application usage and cost using the Heroku dashboard and
such an instance would cost us 7$ a month to run. Lets also mention that we can access the logs
of the instance using the command line interface using the following command : « heroku logs --
tail --app ml-analysis »

This deployment solution is easy to put in place but is not so scalable. We will now try and deploy
a more scalable architecture.

### AWS

In order to have a more scalable project we will try and deploy our docker container as a Fargate
instance on AWS and make it publicly accessible using a load balancer. We will not use a
certificate ( and so HTTP and not HTTPS ) just to reduce the cost as our application is not really
sensitive in any way.

AWS Fargate is a serverless compute engine for containers. It is part of Amazon Elastic Container
Service (ECS) and Amazon Elastic Kubernetes Service (EKS), allowing you to run containers
without needing to manage the underlying virtual machines (EC2 instances).

We will have an container registry (ECR) were we store our container images. This image will then
be pulled into an AWS Fargate task. In order to have readable logs we will need to configure AWS
CloudWatch. An other consideration to have is that in order to have a working load balancer in
AWS, it needs to have access to subnets in two different availability zones inside the region we
are deploying to. In our case we will deploy to EU-WEST-3 (The Paris region in AWS) and we will
use the availability zones A and B inside this zone for our subnetwork. This subnetwork is dealt in
the VPC part of AWS.

This method of deployment necessitates a lot more configuration and knowledge about cloud
architecture and so is more complicated to deploy. But in the same time it offers almost infinite
customisation.


Let’s have a look at the architecture we are trying to implement :

Since we need to create a lot of elements in this deployment we will be using Terraform to ease
our deployment process. This will allow us to have a code file ( In our case a main.tf file ) that will
declare our complete structure and by comparison with the current state of my AWS account,
deploy, update or destroy the needed components. This reduces by a lot the number of input
needed into the AWS console at each deployments.
Once the initial deployment is made, the terraform file will be used only when a modification of the
architecture is needed. I we change the code logic, a simple push of the updated container into
ECR will trigger a Blue/Green deployment of the newly updated task. Note that a blue green
deployment allow to never have the service down.

We now have a fully working deployed version on AWS accessible at :
[http://fastapi-application-lb-1541022285.eu-west-3.elb.amazonaws.com](http://fastapi-application-lb-1541022285.eu-west-3.elb.amazonaws.com)

We are now able to deploy simple and more complex cloud architecture on two important cloud
provider in the marked. By doing this, we now have build a tool to analyses Cisco networks, this
tool is scalable and configurable.

## 5. Results

### A. Base Results

As we were more focused on building a complete tool (scalable an parametrisable) we did not
focused as much on the results of the algorithms. Therefore we will not really provide a complete
and detailed benchmark of all the algorithms that we implemented. ( Girvan-Newman, Louvain,
Label Propagation, Spectral Clustering, Modularity Maximisation, Kernighan-Lin )


This is mainly due to the fact that running those algorithms onto real dataset files is too long to be
processed on our machines. Therefore we decided to transform the problematic from
benchmarking the algorithm to actually building a tool to apply those algorithms.

We did analyse the results we obtained on smaller graphs dataset.
For exemple in the case of a two days capture with no edges saved we sendup with the following
histogram for the ground truth :

This is the Girvan-Newman algorithm output :


This is the Louvain algorithm output :

Let’s start by analysing those three outputs.

First the ground truth is showing that the majority of group sizes are small, clustering tightly near
the lower end of the spectrum (sizes of 1-3 dominate).This suggests the ground truth network has
many small, isolated groups or tightly packed nodes.

The Girvan-Newman algorithm outputs one dense core and a single isolated node.This indicates
that the algorithm primarily separates the network into two components:

- A central, densely connected group.
- A distant, isolated node or subgroup.
The Girvan-Newman output does not fully align with the ground truth. While the ground truth
suggests many small groups, Girvan-Newman produces only two communities: a large cluster
and a single outlier. The algorithm’s focus on global separation through edge removal causes it to
overlook the small, localised groups present in the ground truth.

The Louvain algorithm identifies multiple communities (up to 8, as indicated by the colour scale).
These communities are detected within the dense core, and it also identifies the isolated node as
a separate community.
The modularity-based method successfully uncovers smaller substructures within the central
cluster, aligning more closely with the fine-grained fragmentation seen in the histogram. The
Louvain algorithm output better aligns with the ground, by detecting several smaller communities,
it captures the fragmented nature of the network more accurately.

### B. Advanced

We also implemented more advanced solutions using different libraries from the networkx using
more machine learning principles such as Spectral Clustering :


The Spectral Clustering algorithm divides the network into 9 communities (as indicated by the
colour bar ranging from 0 to 9).
Nodes in the dense core are split into many smaller groups, each represented by a distinct colour.
The isolated node is assigned its own community (colour 0), consistent with its disconnection
from the core.

The Spectral Clustering method provides a fine-grained partition of the network.
The densely connected core, which appeared as a single group under Girvan-Newman and
Kernighan-Lin, is now split into multiple sub-communities.

Spectral Clustering is the most coherent with the ground truth so far as it successfully detects
multiple small groups within the dense core and separates the isolated node. This aligns well with
the highly fragmented nature of the network as indicated by the ground truth histogram.

### C. Notes

Please note that evaluating these algorithms is highly dependent on the file ran on. Those
algorithms are all efficient at some specific task applied to some specific format of data. In our
results the Girvan-Newman algorithm performed poorly due to the fact that it generalises too
much in our case, working with small files, but in other it might outperform Louvain.

To take a concrete example the Label propagation algorithm here perform very poorly as it sole
concept is to explore networks which is here limited with very small networks. But label
propagation was the best solution I could find in an other project that was trying to map a web
site by exploring the HTML code of each pages with the end-goal to create a visual map of all the
webpages attached to a root url.


## 6. Conclusion

In conclusion, this project successfully demonstrates the application of various machine learning
algorithms for community detection within Cisco network data. By leveraging frameworks like
NetworkX and deploying the tool on scalable cloud infrastructures (Heroku and AWS), we
achieved a flexible and extensible system capable of analyzing network structures.

The exploration of algorithms such as Girvan-Newman, Louvain, and Spectral Clustering revealed
their varying strengths in detecting communities, with Spectral Clustering aligning most closely
with ground truth data. While runtime limitations constrained large-scale benchmarking, the focus
shifted towards developing a robust tool, emphasizing scalability and usability. Future
enhancements may include optimized algorithms and a more comprehensive evaluation
framework.

This project underscores the potential of integrating machine learning with network analysis,
paving the way for more sophisticated applications in network security and infrastructure
management.


## 7. Sources

### Dataset

- https://archive.ics.uci.edu/dataset/735/
    cisco+secure+workload+networks+of+computing+hosts

### Algorithms

- https://towardsdatascience.com/community-detection-algorithms-9bd8951e7dae
- https://medium.com/analytics-vidhya/girvan-newman-the-clustering-technique-in-network-
    analysis-27fe6d665c
- https://medium.com/analytics-vidhya/implement-louvain-community-detection-algorithm-
    using-python-and-gephi-with-visualization-871250fb2f
- https://scikit-learn.org/1.5/modules/generated/sklearn.cluster.SpectralClustering.html
- https://networkx.org/

### Development

- https://medium.com/python-in-plain-english/elevate-your-python-projects-automate-five-key-
    development-tasks-with-pre-commit-hooks-81621b57a
- https://akshaykhatale.medium.com/deploy-fastapi-on-heroku-using-docker-container-
    a920f839de9b
- https://devcenter.heroku.com/categories/python-support
- https://fastapi.tiangolo.com/reference/templating/

## 8. Production

### Repository

- https://github.com/malclement/MLDataAnalysis

### Heroku

- https://ml-analysis-751e2972b3a3.herokuapp.com

### AWS

- [http://fastapi-application-lb-1541022285.eu-west-3.elb.amazonaws.com](http://fastapi-application-lb-1541022285.eu-west-3.elb.amazonaws.com)


